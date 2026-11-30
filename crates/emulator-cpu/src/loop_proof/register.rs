//! Exact fast-forward of signed ARM countdown loops whose writes are confined
//! to registers. One nested countdown is allowed when its initial counter is
//! invariant in the outer loop.
use super::{Op, Operand, Proof, State, a32};

/// A counting loop that shifts an unsigned register right until it is at
/// most an immediate bound, incrementing a separate register each iteration.
pub struct ShiftCountLoop {
    shifted: usize,
    counter: usize,
    shift: u32,
    step: u32,
    bound: u32,
    compare: Op,
}

impl ShiftCountLoop {
    /// Decode the three instructions before a BHI back to the shift.
    pub fn decode([shift, increment, compare]: [u32; 3]) -> Option<Self> {
        let Op::Data {
            opcode: 13,
            flags: false,
            dst: shifted,
            lhs: 0,
            rhs: Operand::Register(source, 1, shift),
        } = a32::decode(shift)?
        else {
            return None;
        };
        let Op::Data {
            opcode: 4,
            flags: false,
            dst: counter,
            lhs,
            rhs: Operand::Immediate(step, _),
        } = a32::decode(increment)?
        else {
            return None;
        };
        let compare = a32::decode(compare)?;
        let Op::Data {
            opcode: 10,
            flags: true,
            lhs: compared,
            rhs: Operand::Immediate(bound, _),
            ..
        } = compare
        else {
            return None;
        };
        if shifted != source || shifted != compared || counter != lhs || shifted == counter {
            return None;
        }
        Some(Self {
            shifted,
            counter,
            shift: if shift == 0 { 32 } else { shift },
            step,
            bound,
            compare,
        })
    }

    /// Consume complete iterations from the taken branch, leaving the PC at
    /// the branch after the last comparison.
    pub fn advance(&self, mut state: State, budget: u64) -> Option<(State, u64)> {
        const COST: u64 = 4;
        if !crate::arm::condition_passes(8, state.cpsr) || budget < COST {
            return None;
        }
        let value = state.registers[self.shifted];
        let bit_difference = self
            .bound
            .leading_zeros()
            .saturating_sub(value.leading_zeros());
        let estimate = bit_difference.div_ceil(self.shift).max(1);
        let shifted = |rounds| value.checked_shr(rounds * self.shift).unwrap_or(0);
        // At the estimate the value has at most as many bits as the bound.
        // If it is still larger, one more right shift makes it smaller.
        let until_exit = estimate + u32::from(shifted(estimate) > self.bound);
        let rounds = u64::from(until_exit).min(budget / COST) as u32;
        state.registers[self.shifted] = shifted(rounds);
        state.registers[self.counter] =
            state.registers[self.counter].wrapping_add(self.step.wrapping_mul(rounds));
        let state = Proof::apply_ops(state, &[self.compare], |_, _| None).ok()?;
        Some((state, u64::from(rounds) * COST))
    }
}

pub struct RegisterLoop {
    start: u64,
    branch: u64,
    counter: usize,
    before: Vec<Op>,
    inner: Option<(Operand, Box<RegisterLoop>)>,
    after: Vec<Op>,
    instructions: u64,
    inputs: u16,
    writes: u16,
}

impl RegisterLoop {
    /// `no_effect` classifies architectural operations that this processor
    /// model guarantees have no observable effect for the duration of the run.
    pub fn decode(start: u64, bytes: &[u8], no_effect: impl Fn(u32) -> bool) -> Option<Self> {
        let (words, []) = bytes.as_chunks::<4>() else {
            return None;
        };
        let words: Vec<_> = words.iter().copied().map(u32::from_le_bytes).collect();
        Self::parse(start, &words, &no_effect, true)
    }

    fn parse(
        start: u64,
        words: &[u32],
        no_effect: &impl Fn(u32) -> bool,
        nested: bool,
    ) -> Option<Self> {
        let (&branch, body) = words.split_last()?;
        if branch >> 28 != 10 || a32::target(start + 4 * body.len() as u64, branch)? != start {
            return None;
        }
        let (&last, _) = body.split_last()?;
        let Op::Data {
            opcode: 2,
            flags: true,
            dst: counter,
            lhs,
            rhs: Operand::Immediate(1, _),
        } = a32::decode(last)?
        else {
            return None;
        };
        if counter != lhs {
            return None;
        };

        let decode = |words: &[u32]| {
            words
                .iter()
                .map(|&word| {
                    if no_effect(word) {
                        Some(Op::NoEffect)
                    } else {
                        a32::decode(word)
                    }
                })
                .collect::<Option<Vec<_>>>()
        };
        let mut inner = None;
        let (prefix, suffix) = if let Some((index, &word)) = body
            .iter()
            .enumerate()
            .find(|&(_, word)| word & 0x0e00_0000 == 0x0a00_0000)
        {
            if !nested {
                return None;
            }
            let at = start + 4 * index as u64;
            let target = a32::target(at, word)?;
            let from = usize::try_from(target.checked_sub(start)? / 4).ok()?;
            let child = Self::parse(target, body.get(from..=index)?, no_effect, false)?;
            let prefix = body.get(..from)?;
            let Op::Data {
                opcode: 13,
                flags: false,
                dst,
                rhs: initial @ (Operand::Immediate(..) | Operand::Register(_, 0, 0)),
                ..
            } = a32::decode(*prefix.last()?)?
            else {
                return None;
            };
            if dst != child.counter {
                return None;
            }
            inner = Some((initial, Box::new(child)));
            (prefix, body.get(index + 1..)?)
        } else {
            (&body[..0], body)
        };

        let before = decode(prefix)?;
        let after = decode(suffix)?;
        let mut inputs = 0;
        let mut writes = 0;
        let mut record = |reads, destinations| {
            inputs |= reads & !writes;
            writes |= destinations;
        };
        for &op in &before {
            let (reads, destinations) = reads_writes(op)?;
            record(reads, destinations);
        }
        if let Some((_, child)) = &inner {
            record(child.inputs, child.writes);
        }
        let (decrement, rest) = after.split_last()?;
        for &op in rest {
            let (reads, destinations) = reads_writes(op)?;
            record(reads, destinations);
        }
        let counter_mask = 1 << counter;
        if writes & counter_mask != 0 || inputs & writes != 0 {
            return None;
        }
        let (reads, destinations) = reads_writes(*decrement)?;
        inputs |= reads & !writes;
        writes |= destinations;
        if let Some((Operand::Register(register, _, _), _)) = &inner
            && writes & (1 << register) != 0
        {
            return None;
        }

        Some(Self {
            start,
            branch: start + 4 * body.len() as u64,
            counter,
            instructions: (before.len() + after.len() + 1) as u64,
            before,
            inner,
            after,
            inputs,
            writes,
        })
    }

    /// The outermost loop whose body holds `pc`, decoded from `code`, the
    /// instruction bytes from `base` on. Each candidate is a later branch
    /// back to at most `pc`; the farthest one that decodes is the outermost.
    pub fn enclosing(
        base: u64,
        code: &[u8],
        pc: u64,
        no_effect: impl Fn(u32) -> bool,
    ) -> Option<Self> {
        let first = usize::try_from(pc.checked_sub(base)? / 4).ok()?;
        let (words, _) = code.as_chunks::<4>();
        let head = |at: usize| {
            let word = u32::from_le_bytes(words[at]);
            let start = a32::target(base + 4 * at as u64, word)?;
            (word >> 28 == 10 && start <= pc && start >= base).then_some(start)
        };
        // Most code has no such branch: decide that before decoding.
        let last = (first..words.len()).rev().find(|&at| head(at).is_some())?;
        let words: Vec<_> = words[..=last]
            .iter()
            .copied()
            .map(u32::from_le_bytes)
            .collect();
        (first..=last).rev().find_map(|at| {
            let start = head(at)?;
            let from = ((start - base) / 4) as usize;
            Self::parse(start, &words[from..=at], &no_effect, true)
        })
    }

    /// The loop head and the address of the branch that closes the loop.
    pub fn span(&self) -> (u64, u64) {
        (self.start, self.branch)
    }

    /// Execute at most `budget` entries from `pc`, an instruction of this
    /// loop, one entry per instruction as the processor counts them. A taken
    /// branch evaluates the whole iterations that fit at once. Returns the
    /// state, the next PC (the one after the branch once the loop is left)
    /// and the entries consumed.
    pub fn run(&self, mut state: State, mut pc: u64, budget: u64) -> Option<(State, u64, u64)> {
        let mut entries = 0;
        while entries < budget && (self.start..=self.branch).contains(&pc) {
            if pc == self.branch {
                if !crate::arm::condition_passes(10, state.cpsr) {
                    pc += 4;
                } else if let Some((next, consumed)) = self.advance(state, budget - entries) {
                    state = next;
                    entries += consumed;
                    continue;
                } else {
                    pc = self.start;
                }
                entries += 1;
                continue;
            }
            let mut index = ((pc - self.start) / 4) as usize;
            let op = if let Some(&op) = self.before.get(index) {
                op
            } else {
                index -= self.before.len();
                if let Some((_, child)) = &self.inner {
                    let (start, branch) = child.span();
                    if pc <= branch {
                        let (next, at, consumed) = child.run(state, pc, budget - entries)?;
                        (state, pc) = (next, at);
                        entries += consumed;
                        continue;
                    }
                    index -= ((branch - start) / 4 + 1) as usize;
                }
                *self.after.get(index)?
            };
            state = Proof::apply_ops(state, &[op], |_, _| None).ok()?;
            pc += 4;
            entries += 1;
        }
        Some((state, pc, entries))
    }

    /// Return the new state at the same branch and exact guest entries
    /// consumed. The last iteration is evaluated with its real counter.
    pub fn advance(&self, state: State, budget: u64) -> Option<(State, u64)> {
        if !crate::arm::condition_passes(10, state.cpsr) {
            return None;
        }
        let counter = state.registers[self.counter];
        let rounds = Self::iterations(counter)?;
        let cost = self.cost(state)?;
        let count = rounds.min(budget / cost);
        if count == 0 {
            return None;
        }
        let state = self.evaluate(state, counter - (count - 1) as u32)?;
        Some((state, count * cost))
    }

    fn iterations(counter: u32) -> Option<u64> {
        i32::try_from(counter).ok().map(|_| u64::from(counter) + 1)
    }

    fn cost(&self, state: State) -> Option<u64> {
        let inner = if let Some((initial, child)) = &self.inner {
            Self::iterations(initial.value(state).0)?.checked_mul(child.instructions)?
        } else {
            0
        };
        self.instructions.checked_add(inner)
    }

    fn evaluate(&self, mut state: State, last_counter: u32) -> Option<State> {
        state.registers[self.counter] = last_counter;
        state = Proof::apply_ops(state, &self.before, |_, _| None).ok()?;
        if let Some((_, child)) = &self.inner {
            // The nested loop executes to completion. Its last body begins
            // at zero and the parent's initialization proves the count.
            state = child.evaluate(state, 0)?;
        }
        Proof::apply_ops(state, &self.after, |_, _| None).ok()
    }
}

fn reads_writes(op: Op) -> Option<(u16, u16)> {
    let Op::Data {
        opcode,
        dst,
        lhs,
        rhs,
        ..
    } = op
    else {
        return matches!(op, Op::NoEffect).then_some((0, 0));
    };
    let rhs = match rhs {
        Operand::Immediate(..) => 0,
        Operand::Register(_, 3, 0) => return None, // RRX consumes incoming carry.
        Operand::Register(r, _, _) => 1 << r,
        Operand::RegisterShift(r, _, shift) => (1 << r) | (1 << shift),
    };
    let inputs = rhs
        | if matches!(opcode, 13 | 15) {
            0
        } else {
            1 << lhs
        };
    let writes = if (8..=11).contains(&opcode) {
        0
    } else {
        1 << dst
    };
    Some((inputs, writes))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::armv7a;

    const NESTED: [u32; 8] = [
        0xe1a0_1003, // mov r1, r3
        0xe184_2511, // orr r2, r4, r1, lsl r5
        0x0e07_2f5a, // dccsweq r2
        0xe251_1001, // subs r1, r1, #1
        0xaaff_fffb, // bge to orr
        0xe082_6000, // add r6, r2, r0
        0xe250_0001, // subs r0, r0, #1
        0xaaff_fff7, // bge to mov
    ];

    fn decode(words: [u32; 8], no_effect: impl Fn(u32) -> bool) -> Option<RegisterLoop> {
        let bytes = words
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>();
        RegisterLoop::decode(0x4000, &bytes, no_effect)
    }

    #[test]
    fn charges_nested_entries_and_reconstructs_flags_at_the_exit() {
        let proof = decode(NESTED, armv7a::data_cache_set_way).unwrap();
        let mut before = State {
            registers: [0; 15],
            cpsr: 0xd3,
        };
        before.registers[0] = 2;
        before.registers[3] = 3;
        before.registers[4] = 7;
        before.registers[5] = 3;

        assert!(proof.advance(before, 19).is_none());
        let (intermediate, entries) = proof.advance(before, 41).unwrap();
        assert_eq!(entries, 40);
        assert_eq!(intermediate.registers[0], 0);
        assert_eq!(intermediate.registers[6], 8);
        assert_eq!(intermediate.cpsr, 0x6000_00d3);
        let (after, entries) = proof.advance(intermediate, 99).unwrap();
        assert_eq!(entries, 20);
        assert_eq!(after.registers[0], u32::MAX);
        assert_eq!(after.registers[1], u32::MAX);
        assert_eq!(after.registers[6], 7);
        assert_eq!(after.cpsr, 0x8000_00d3);
        assert!(proof.advance(after, 99).is_none());
    }

    #[test]
    fn refuses_unmodeled_system_effects_stores_and_variant_nested_counts() {
        assert!(decode(NESTED, |_| false).is_none());
        let mut with_store = NESTED;
        with_store[2] = 0xe580_1000; // str r1, [r0]
        assert!(decode(with_store, armv7a::data_cache_set_way).is_none());
        let mut variant_count = NESTED;
        variant_count[0] = 0xe1a0_1000; // mov r1, r0
        assert!(decode(variant_count, armv7a::data_cache_set_way).is_none());
    }

    /// A clean-and-invalidate by set/way walk over one cache level, between
    /// an unrelated instruction before it and one after it.
    const WALK: [u32; 13] = [
        0xe3a0_0000, // mov r0, #0
        0xe1a0_9004, // mov r9, r4
        0xe18a_b519, // orr r11, r10, r9, lsl r5
        0xe18b_b217, // orr r11, r11, r7, lsl r2
        0xe356_0001, // cmp r6, #1
        0x0e07_bf5e, // dccisweq r11
        0xe356_0002, // cmp r6, #2
        0x0e07_bf5a, // dccsweq r11
        0xe259_9001, // subs r9, r9, #1
        0xaaff_fff7, // bge to the first orr
        0xe257_7001, // subs r7, r7, #1
        0xaaff_fff4, // bge to mov r9, r4
        0xf57f_f04f, // dsb sy
    ];

    fn walk() -> (RegisterLoop, State) {
        let bytes = WALK
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>();
        let walk =
            RegisterLoop::enclosing(0x4000, &bytes, 0x4010, armv7a::data_cache_set_way).unwrap();
        let mut state = State {
            registers: [0; 15],
            cpsr: 0x6000_015f,
        };
        state.registers[2] = 6; // set shift
        state.registers[4] = 7; // ways - 1
        state.registers[5] = 29; // way shift
        state.registers[6] = 1; // clean and invalidate
        state.registers[7] = 20; // sets - 1
        state.registers[10] = 2; // level 2
        (walk, state)
    }

    #[test]
    fn finds_the_outermost_loop_from_any_instruction_of_it() {
        let bytes = WALK
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>();
        for pc in (0x4004..=0x402c).step_by(4) {
            let walk =
                RegisterLoop::enclosing(0x4000, &bytes, pc, armv7a::data_cache_set_way).unwrap();
            assert_eq!(walk.span(), (0x4004, 0x402c), "{pc:#x}");
        }
        for pc in [0x4000, 0x4030] {
            assert!(
                RegisterLoop::enclosing(0x4000, &bytes, pc, armv7a::data_cache_set_way).is_none()
            );
        }
        assert!(RegisterLoop::enclosing(0x4000, &bytes, 0x4010, |_| false).is_none());
    }

    #[test]
    fn runs_exact_entries_from_any_instruction_like_single_steps() {
        let (walk, start) = walk();
        // Single entries never evaluate whole iterations: they are the
        // instruction-by-instruction reference.
        let mut reference = vec![(start, 0x4004)];
        loop {
            let (state, pc) = *reference.last().unwrap();
            let (state, pc, entries) = walk.run(state, pc, 1).unwrap();
            if entries == 0 {
                break;
            }
            reference.push((state, pc));
        }
        // 21 sets of 8 ways, 8 instructions per way and 3 per set.
        assert_eq!(reference.len() - 1, 21 * (8 * 8 + 3));
        let (last, exit) = *reference.last().unwrap();
        assert_eq!(exit, 0x4030);
        assert_eq!(last.registers[7], u32::MAX);
        assert_eq!(last.registers[9], u32::MAX);
        assert_eq!(last.registers[11], 2);
        assert_eq!(last.cpsr, 0x8000_015f);
        for from in (0..reference.len()).step_by(7) {
            for budget in [1, 2, 7, 8, 9, 66, 67, 68, 500, 1000, 5000] {
                let (state, pc) = reference[from];
                let (after, next, entries) = walk.run(state, pc, budget).unwrap();
                let to = (from + budget as usize).min(reference.len() - 1);
                assert_eq!(entries as usize, to - from, "from {from} budget {budget}");
                assert_eq!((after, next), reference[to], "from {from} budget {budget}");
            }
        }
    }
}
