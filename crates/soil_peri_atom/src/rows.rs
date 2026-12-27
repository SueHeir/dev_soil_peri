//! Row format of [`PeriAtom`] in checkpoints and rank-to-rank messages.
//!
//! A row starts with [`TRACKED_HEADER`], the plane code, the displacement, and the widths of the
//! reference box and of the current one. Rows of versions that
//! did not track displacements start with [`ROW_HEADER`] and the plane code in 2-D, and with the
//! reference position in 3-D.

use std::any::{type_name, Any};

use soil_core::{apply_permutation_in_place, AtomData, AtomDataRegistrationError};

use crate::PeriAtom;

/// First value of a row that records its plane condition; no coordinate takes this value.
const ROW_HEADER: f64 = -1.0e300;
/// First value of a row that records its displacement as well.
const TRACKED_HEADER: f64 = -1.1e300;

/// Applies `$op!(self, column)` to every column.
macro_rules! each_column {
    ($op:ident, $rows:expr) => {
        $op!($rows, ref_pos);
        $op!($rows, volume);
        $op!($rows, n0);
        $op!($rows, damage);
        $op!($rows, displacement);
        $op!($rows, plane);
    };
}

impl AtomData for PeriAtom {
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
        self.ref_pos.len()
    }

    unsafe fn push_default(&mut self) {
        macro_rules! op {
            ($rows:expr, $column:ident) => {
                $rows.$column.push(Default::default());
            };
        }
        each_column!(op, self);
        *self.displacement.last_mut().expect("a row was just added") = [f64::NAN; 3];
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
        each_column!(op, self);
        Ok(())
    }

    unsafe fn truncate(&mut self, n: usize) {
        macro_rules! op {
            ($rows:expr, $column:ident) => {
                $rows.$column.truncate(n);
            };
        }
        each_column!(op, self);
    }

    unsafe fn swap_remove(&mut self, i: usize) {
        macro_rules! op {
            ($rows:expr, $column:ident) => {
                $rows.$column.swap_remove(i);
            };
        }
        each_column!(op, self);
    }

    fn pack(&self, i: usize, buf: &mut Vec<f64>) {
        if !self.displacement[i][0].is_nan() {
            buf.extend([TRACKED_HEADER, self.plane[i]]);
            buf.extend(self.displacement[i]);
            buf.extend(self.reference_box);
            buf.extend(self.current_box);
        } else if self.plane[i] != 0.0 {
            buf.extend([ROW_HEADER, self.plane[i]]);
        }
        buf.extend(self.ref_pos[i]);
        buf.extend([self.volume[i], self.n0[i], self.damage[i]]);
    }

    unsafe fn unpack(&mut self, buf: &[f64]) -> usize {
        let (plane, displacement, at) = if buf[0] == TRACKED_HEADER {
            self.reference_box = [buf[5], buf[6], buf[7]];
            self.current_box = [buf[8], buf[9], buf[10]];
            (buf[1], [buf[2], buf[3], buf[4]], 11)
        } else if buf[0] == ROW_HEADER {
            (buf[1], [f64::NAN; 3], 2)
        } else {
            (0.0, [f64::NAN; 3], 0)
        };
        let row = &buf[at..at + 6];
        self.ref_pos.push([row[0], row[1], row[2]]);
        self.volume.push(row[3]);
        self.n0.push(row[4]);
        self.damage.push(row[5]);
        self.plane.push(plane);
        self.displacement.push(displacement);
        at + 6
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
        each_column!(op, self);
    }

    fn pack_forward(&self, i: usize, buf: &mut Vec<f64>) {
        buf.extend(self.ref_pos[i]);
        buf.push(self.volume[i]);
        buf.extend(self.displacement[i]);
    }

    fn unpack_forward(&mut self, i: usize, buf: &[f64]) -> usize {
        self.ref_pos[i] = [buf[0], buf[1], buf[2]];
        self.volume[i] = buf[3];
        self.displacement[i] = [buf[4], buf[5], buf[6]];
        7
    }

    fn forward_comm_size(&self) -> usize {
        7
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_of_every_version_are_read() {
        let mut rows = PeriAtom::new();
        let plain = [1.0, 2.0, 3.0, 4.0, 5.0, 0.5];
        // SAFETY: the rows are not part of a particle store.
        assert_eq!(unsafe { rows.unpack(&plain) }, 6);
        let mut buf = Vec::new();
        rows.pack(0, &mut buf);
        assert_eq!(buf, plain);
        rows.plane[0] = 2.0;
        rows.pack(0, &mut buf);
        rows.displacement[0] = [0.0, -7.5, 0.25];
        (rows.reference_box, rows.current_box) = ([8.0; 3], [8.0, 9.0, 8.0]);
        rows.pack(0, &mut buf);
        let (mut read, mut at) = (PeriAtom::new(), 0);
        while at < buf.len() {
            // SAFETY: the rows are not part of a particle store.
            at += unsafe { read.unpack(&buf[at..]) };
        }
        assert_eq!(read.plane, [0.0, 2.0, 2.0]);
        assert_eq!(read.ref_pos, [[1.0, 2.0, 3.0]; 3]);
        assert!(read.displacement[0][1].is_nan() && read.displacement[1][1].is_nan());
        assert_eq!(read.displacement[2], [0.0, -7.5, 0.25]);
        assert_eq!((read.reference_box, read.current_box), ([8.0; 3], [8.0, 9.0, 8.0]));
        assert_eq!((read.n0[1], read.damage[1]), (5.0, 0.5));
        assert!(read.validate_rows(3).is_ok());
    }
}
