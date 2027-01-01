//! Row format of [`PeriThermalAtom`] in checkpoints and rank-to-rank messages.
//!
//! A row whose correction rule is recorded starts with [`ROW_HEADER`] and the rule. A row without
//! the header, as in checkpoints written before the rule existed, starts with its temperature.

// `AtomData` declares its structural operations as `unsafe fn`; none of them does anything unsafe.
#![allow(unsafe_code)]

use std::any::{type_name, Any};

use soil_core::{apply_permutation_in_place, AtomData, AtomDataRegistrationError};

use super::PeriThermalAtom;

/// First value of a row that records its correction rule; no temperature takes this value.
const ROW_HEADER: f64 = -1.0e300;

/// Stands for a heat rate that is NaN, which a JSON checkpoint cannot hold.
const NO_RATE: f64 = -1.0e300;

/// One per-point value stored as consecutive `f64`s.
trait Value: Copy {
    const ZERO: Self;
    const SIZE: usize;
    fn write(&self, buf: &mut Vec<f64>);
    fn read(buf: &[f64]) -> Self;
}

impl Value for f64 {
    const ZERO: Self = 0.0;
    const SIZE: usize = 1;
    fn write(&self, buf: &mut Vec<f64>) {
        buf.push(*self);
    }
    fn read(buf: &[f64]) -> Self {
        buf[0]
    }
}

impl Value for [f64; 3] {
    const ZERO: Self = [0.0; 3];
    const SIZE: usize = 3;
    fn write(&self, buf: &mut Vec<f64>) {
        buf.extend_from_slice(self);
    }
    fn read(buf: &[f64]) -> Self {
        [buf[0], buf[1], buf[2]]
    }
}

fn push_from<T: Value>(column: &mut Vec<T>, buf: &[f64], at: &mut usize) {
    column.push(T::read(&buf[*at..]));
    *at += T::SIZE;
}

fn set_from<T: Value>(row: &mut T, buf: &[f64], at: &mut usize) {
    *row = T::read(&buf[*at..]);
    *at += T::SIZE;
}

fn size_of_value<T: Value>(_: &[T]) -> usize {
    T::SIZE
}

fn zero_of<T: Value>(_: &[T]) -> T {
    T::ZERO
}

/// Applies `$op!(self, column)` to every column in checkpoint order.
macro_rules! each_stored_column {
    ($op:ident, $rows:expr) => {
        $op!($rows, temperature);
        $op!($rows, conductivity);
        $op!($rows, conductivity_ortho);
        $op!($rows, ortho_frame_d1);
        $op!($rows, ortho_frame_d2);
        $op!($rows, heat_capacity);
        $op!($rows, heat_source);
        $op!($rows, heat_rate);
        $op!($rows, surface_correction);
        $op!($rows, surface_correction_shear);
        $op!($rows, eigenstrain);
        $op!($rows, inelastic_theta);
    };
}

/// Applies `$op!(self, column)` to every column sent to ghost rows each step.
macro_rules! each_forwarded_column {
    ($op:ident, $rows:expr) => {
        $op!($rows, temperature);
        $op!($rows, conductivity);
        $op!($rows, conductivity_ortho);
        $op!($rows, ortho_frame_d1);
        $op!($rows, ortho_frame_d2);
        $op!($rows, surface_correction);
        $op!($rows, surface_correction_shear);
        $op!($rows, eigenstrain);
        $op!($rows, inelastic_theta);
    };
}

impl AtomData for PeriThermalAtom {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn snapshot(&self) -> Box<dyn AtomData> {
        Box::new(self.clone())
    }

    fn len(&self) -> usize {
        self.temperature.len()
    }

    unsafe fn push_default(&mut self) {
        macro_rules! op {
            ($rows:expr, $column:ident) => {
                let zero = zero_of(&$rows.$column);
                $rows.$column.push(zero);
            };
        }
        each_stored_column!(op, self);
        op!(self, correction_rule);
    }

    fn validate_rows(&self, expected: usize) -> Result<(), AtomDataRegistrationError> {
        macro_rules! op {
            ($rows:expr, $column:ident) => {
                if $rows.$column.len() != expected {
                    return Err(AtomDataRegistrationError::RowCountMismatch {
                        type_name: type_name::<Self>(),
                        expected,
                        actual: $rows.$column.len(),
                    });
                }
            };
        }
        each_stored_column!(op, self);
        op!(self, correction_rule);
        Ok(())
    }

    unsafe fn truncate(&mut self, n: usize) {
        macro_rules! op {
            ($rows:expr, $column:ident) => {
                $rows.$column.truncate(n);
            };
        }
        each_stored_column!(op, self);
        op!(self, correction_rule);
    }

    unsafe fn swap_remove(&mut self, i: usize) {
        macro_rules! op {
            ($rows:expr, $column:ident) => {
                $rows.$column.swap_remove(i);
            };
        }
        each_stored_column!(op, self);
        op!(self, correction_rule);
    }

    fn pack(&self, i: usize, buf: &mut Vec<f64>) {
        if self.correction_rule[i] != 0.0 {
            buf.extend_from_slice(&[ROW_HEADER, self.correction_rule[i]]);
        }
        macro_rules! op {
            ($rows:expr, heat_rate) => {
                let rate = $rows.heat_rate[i];
                buf.push(if rate.is_nan() { NO_RATE } else { rate });
            };
            ($rows:expr, $column:ident) => {
                $rows.$column[i].write(buf);
            };
        }
        each_stored_column!(op, self);
    }

    unsafe fn unpack(&mut self, buf: &[f64]) -> usize {
        let mut at = 0;
        let mut rule = 0.0;
        if buf[0] == ROW_HEADER {
            rule = buf[1];
            at = 2;
        }
        macro_rules! op {
            ($rows:expr, $column:ident) => {
                push_from(&mut $rows.$column, buf, &mut at);
            };
        }
        each_stored_column!(op, self);
        self.correction_rule.push(rule);
        if let Some(rate) = self.heat_rate.last_mut().filter(|rate| **rate == NO_RATE) {
            *rate = f64::NAN;
        }
        at
    }

    unsafe fn apply_permutation(&mut self, perm: &[usize], n: usize) {
        // SAFETY: the caller upholds the same contract as `apply_permutation_with_scratch`.
        unsafe { self.apply_permutation_with_scratch(perm, n, &mut Vec::new()) };
    }

    unsafe fn apply_permutation_with_scratch(
        &mut self,
        perm: &[usize],
        n: usize,
        visited: &mut Vec<bool>,
    ) {
        macro_rules! op {
            ($rows:expr, $column:ident) => {
                apply_permutation_in_place(&mut $rows.$column, perm, n, visited);
            };
        }
        each_stored_column!(op, self);
        op!(self, correction_rule);
    }

    fn pack_forward(&self, i: usize, buf: &mut Vec<f64>) {
        macro_rules! op {
            ($rows:expr, $column:ident) => {
                $rows.$column[i].write(buf);
            };
        }
        each_forwarded_column!(op, self);
    }

    fn unpack_forward(&mut self, i: usize, buf: &[f64]) -> usize {
        let mut at = 0;
        macro_rules! op {
            ($rows:expr, $column:ident) => {
                set_from(&mut $rows.$column[i], buf, &mut at);
            };
        }
        each_forwarded_column!(op, self);
        at
    }

    fn forward_comm_size(&self) -> usize {
        let mut size = 0;
        macro_rules! op {
            ($rows:expr, $column:ident) => {
                size += size_of_value(&$rows.$column);
            };
        }
        each_forwarded_column!(op, self);
        size
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn numbered_row(rule: f64) -> PeriThermalAtom {
        let mut rows = PeriThermalAtom::new();
        let values: Vec<f64> = (1..=22).map(f64::from).collect();
        // SAFETY: the rows are not part of a particle store.
        assert_eq!(unsafe { rows.unpack(&values) }, values.len());
        rows.correction_rule[0] = rule;
        rows
    }

    #[test]
    fn a_row_without_a_rule_keeps_the_original_layout() {
        let rows = numbered_row(0.0);
        assert_eq!(rows.temperature, [1.0]);
        assert_eq!(rows.surface_correction, [[15.0, 16.0, 17.0]]);
        assert_eq!(rows.inelastic_theta, [22.0]);
        let mut buf = Vec::new();
        rows.pack(0, &mut buf);
        assert_eq!(buf, (1..=22).map(f64::from).collect::<Vec<_>>());
    }

    #[test]
    fn a_recorded_rule_survives_packing_beside_unrecorded_rows() {
        let mut buf = Vec::new();
        for rule in [4.0, 0.0, 2.0] {
            numbered_row(rule).pack(0, &mut buf);
        }
        let (mut rows, mut at) = (PeriThermalAtom::new(), 0);
        while at < buf.len() {
            // SAFETY: the rows are not part of a particle store.
            at += unsafe { rows.unpack(&buf[at..]) };
        }
        assert_eq!(rows.correction_rule, [4.0, 0.0, 2.0]);
        assert_eq!(rows.temperature, [1.0; 3]);
        assert!(rows.validate_rows(3).is_ok());
    }

    #[test]
    fn a_rate_that_was_left_out_is_stored_as_a_finite_number() {
        let mut rows = numbered_row(4.0);
        rows.heat_rate[0] = f64::NAN;
        let mut buf = Vec::new();
        rows.pack(0, &mut buf);
        assert!(buf.iter().all(|value| value.is_finite()));
        // SAFETY: the rows are not part of a particle store.
        assert_eq!(unsafe { rows.unpack(&buf) }, buf.len());
        assert!(rows.heat_rate[1].is_nan());
        assert_eq!((rows.heat_source[1], rows.surface_correction[1]), (13.0, [15.0, 16.0, 17.0]));
    }

    #[test]
    fn forwarded_rows_overwrite_only_forwarded_columns() {
        let source = numbered_row(4.0);
        let mut ghost = PeriThermalAtom::new();
        // SAFETY: the rows are not part of a particle store.
        unsafe { ghost.push_default() };
        let mut buf = Vec::new();
        source.pack_forward(0, &mut buf);
        assert_eq!(buf.len(), source.forward_comm_size());
        assert_eq!(ghost.unpack_forward(0, &buf), buf.len());
        assert_eq!(ghost.surface_correction, source.surface_correction);
        assert_eq!(ghost.inelastic_theta, source.inelastic_theta);
        assert_eq!((ghost.heat_capacity[0], ghost.heat_rate[0]), (0.0, 0.0));
    }
}
