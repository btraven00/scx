#![allow(dead_code)] // TODO: remove when done with porting.
use std::collections::{HashMap, HashSet};

/// Index of `s` in `levels`, appending it if a new value.
fn intern(levels: &mut Vec<String>, pos: &mut HashMap<String, u32>, s: &str) -> u32 {
    if let Some(&i) = pos.get(s) {
        return i;
    }
    let i = levels.len() as u32;
    levels.push(s.to_string());
    pos.insert(s.to_string(), i);
    i
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CatError {
    /// `codes` and `missing` differ in length.
    #[error("{codes} codes but {missing} missing flags")]
    LengthMismatch { codes: usize, missing: usize },
    /// A present (non-missing) code does not index a level.
    #[error("row {row} has code {code}, but there are only {n_levels} levels")]
    CodeOutOfRange {
        row: usize,
        code: u32,
        n_levels: usize,
    },
    /// The same label appears twice in `levels`.
    #[error("level '{0}' appears more than once")]
    DuplicateLevel(String),
}

#[derive(Debug, Clone)]
pub struct Categorical {
    codes: Vec<Option<u32>>, // None = NA
    levels: Vec<String>,
}

impl Categorical {
    /// No rows, no levels.
    pub fn empty() -> Self {
        Self {
            codes: Vec::new(),
            levels: Vec::new(),
        }
    }

    /// The triple scx readers produce today: codes, levels, and which rows
    /// are NA. A code at a missing row is a placeholder and is not checked.
    pub fn from_parts(
        codes: Vec<u32>,
        levels: Vec<String>,
        missing: &[bool],
    ) -> Result<Self, CatError> {
        if codes.len() != missing.len() {
            return Err(CatError::LengthMismatch {
                codes: codes.len(),
                missing: missing.len(),
            });
        }
        let mut seen = HashSet::new();
        for l in &levels {
            if !seen.insert(l.as_str()) {
                return Err(CatError::DuplicateLevel(l.clone()));
            }
        }

        let n = levels.len();
        let codes = codes
            .iter()
            .zip(missing)
            .enumerate()
            .map(|(row, (&code, &na))| match () {
                _ if na => Ok(None),
                _ if (code as usize) < n => Ok(Some(code)),
                _ => Err(CatError::CodeOutOfRange {
                    row,
                    code,
                    n_levels: n,
                }),
            })
            .collect::<Result<_, _>>()?;
        Ok(Self { codes, levels })
    }

    /// Levels in order of first appearance; `None` is NA.
    pub fn from_values<S: AsRef<str>>(values: &[Option<S>]) -> Self {
        let mut levels: Vec<String> = Vec::new();
        let mut pos: HashMap<String, u32> = HashMap::new(); // label -> idx in levels
        let mut codes = Vec::with_capacity(values.len());

        for v in values {
            codes.push(
                v.as_ref()
                    .map(|s| intern(&mut levels, &mut pos, s.as_ref())),
            );
        }
        Self { codes, levels }
    }

    pub fn len(&self) -> usize {
        self.codes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn levels(&self) -> &[String] {
        &self.levels
    }

    /// One label per row; `None` is NA. Never panics.
    pub fn decode(&self) -> Vec<Option<&str>> {
        self.codes
            .iter()
            .map(|c| c.map(|i| self.levels[i as usize].as_str()))
            .collect()
    }

    /// Rows `idx`, in that order. Levels are kept whole, as anndata does.
    pub fn take(&self, idx: &[usize]) -> Self {
        Self {
            codes: idx.iter().map(|&i| self.codes[i]).collect(),
            levels: self.levels.clone(),
        }
    }

    /// `self`'s rows then `other`'s. Levels: `self`'s, then `other`'s new ones.
    pub fn concat(self, other: Self) -> Self {
        let mut levels = self.levels;
        let mut codes = self.codes;

        let mut pos: HashMap<String, u32> = levels
            .iter()
            .enumerate()
            .map(|(i, l)| (l.clone(), i as u32))
            .collect();

        let remap: Vec<u32> = other
            .levels
            .iter()
            .map(|l| intern(&mut levels, &mut pos, l))
            .collect();
        codes.extend(other.codes.iter().map(|c| c.map(|i| remap[i as usize])));
        Self { codes, levels }
    }

    /// Back to the triple writers consume. Every present code indexes a level.
    pub fn into_parts(self) -> (Vec<u32>, Vec<String>, Vec<bool>) {
        let (codes, missing) = self
            .codes
            .into_iter()
            .map(|c| (c.unwrap_or(0), c.is_none()))
            .unzip();
        (codes, self.levels, missing)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    /// Rows as labels from a small alphabet, about one in five NA.
    fn values() -> impl Strategy<Value = Vec<Option<String>>> {
        prop::collection::vec(prop::option::weighted(0.8, "[a-e]"), 0..20)
    }

    fn cat() -> impl Strategy<Value = Categorical> {
        values().prop_map(|v| Categorical::from_values(&v))
    }

    /// A valid reader triple: distinct levels (possibly none), in-range codes at
    /// present rows, any code at missing rows. With no levels every row is missing.
    fn parts() -> impl Strategy<Value = (Vec<u32>, Vec<String>, Vec<bool>)> {
        (prop::collection::btree_set("[a-e]{1,3}", 0..5), 0usize..20).prop_flat_map(|(set, n)| {
            let levels: Vec<String> = set.into_iter().collect();
            let k = levels.len() as u32;
            let row = if k == 0 {
                (any::<u32>(), Just(true)).boxed()
            } else {
                prop_oneof![
                    4 => (0..k, Just(false)),
                    1 => (any::<u32>(), Just(true)),
                ]
                .boxed()
            };
            prop::collection::vec(row, n).prop_map(move |rows| {
                let (codes, missing) = rows.into_iter().unzip();
                (codes, levels.clone(), missing)
            })
        })
    }

    fn owned(c: &Categorical) -> Vec<Option<String>> {
        c.decode()
            .into_iter()
            .map(|v| v.map(str::to_string))
            .collect()
    }

    /// Equal as far as a user can tell: same levels in the same order, same rows.
    /// Deliberately not `==`, so the test does not depend on how NA is stored.
    fn same(a: &Categorical, b: &Categorical) -> Result<(), TestCaseError> {
        prop_assert_eq!(a.levels(), b.levels());
        prop_assert_eq!(a.decode(), b.decode());
        Ok(())
    }

    /// Whatever an operation returns must pass the checked constructor
    fn valid(c: &Categorical) -> Result<(), TestCaseError> {
        let (codes, levels, missing) = c.clone().into_parts();
        prop_assert!(Categorical::from_parts(codes, levels, &missing).is_ok());
        Ok(())
    }

    proptest! {
        #[test]
        fn from_values_then_decode_is_identity(v in values()) {
            prop_assert_eq!(owned(&Categorical::from_values(&v)), v);
        }

        #[test]
        fn parts_round_trip((codes, levels, missing) in parts()) {
            let c = Categorical::from_parts(codes.clone(), levels.clone(), &missing).unwrap();
            prop_assert_eq!(c.len(), codes.len());
            let expect: Vec<Option<&str>> = codes
                .iter()
                .zip(&missing)
                .map(|(&code, &na)| (!na).then(|| levels[code as usize].as_str()))
                .collect();
            prop_assert_eq!(c.decode(), expect);

            // What a writer gets back can be indexed without a check.
            let (codes2, levels2, missing2) = c.into_parts();
            prop_assert_eq!(&levels2, &levels);
            prop_assert_eq!(&missing2, &missing);
            for (code, na) in codes2.iter().zip(&missing2) {
                prop_assert!(*na || (*code as usize) < levels2.len());
            }
        }

        #[test]
        fn present_code_out_of_range_is_rejected((mut codes, levels, mut missing) in parts(), row in any::<prop::sample::Index>()) {
            prop_assume!(!codes.is_empty());
            let row = row.index(codes.len());
            codes[row] = levels.len() as u32;
            missing[row] = false;
            let err = Categorical::from_parts(codes, levels.clone(), &missing).unwrap_err();
            prop_assert_eq!(err, CatError::CodeOutOfRange { row, code: levels.len() as u32, n_levels: levels.len() });
        }

        #[test]
        fn concat_is_concatenation_of_rows(a in cat(), b in cat()) {
            let mut expect = owned(&a);
            expect.extend(owned(&b));
            let c = a.concat(b);
            valid(&c)?;
            prop_assert_eq!(owned(&c), expect);
        }

        #[test]
        fn empty_is_the_identity(a in cat()) {
            same(&Categorical::empty().concat(a.clone()), &a)?;
            same(&a.clone().concat(Categorical::empty()), &a)?;
        }

        #[test]
        fn concat_is_associative(a in cat(), b in cat(), c in cat()) {
            same(&a.clone().concat(b.clone()).concat(c.clone()), &a.concat(b.concat(c)))?;
        }

        #[test]
        fn take_commutes_with_decode(a in cat(), picks in prop::collection::vec(any::<prop::sample::Index>(), 0..30)) {
            prop_assume!(!a.is_empty());
            let idx: Vec<usize> = picks.iter().map(|p| p.index(a.len())).collect();
            let taken = a.take(&idx);
            let expect: Vec<Option<&str>> = idx.iter().map(|&i| a.decode()[i]).collect();
            valid(&taken)?;
            prop_assert_eq!(taken.decode(), expect);
            prop_assert_eq!(taken.levels(), a.levels());
        }
    }

    #[test]
    fn all_na_with_no_levels_is_valid() {
        let c = Categorical::from_parts(vec![0, 0], vec![], &[true, true]).unwrap();
        assert_eq!(c.decode(), vec![None, None]);
    }

    #[test]
    fn length_mismatch_is_rejected() {
        let err = Categorical::from_parts(vec![0], vec!["a".into()], &[]).unwrap_err();
        assert_eq!(
            err,
            CatError::LengthMismatch {
                codes: 1,
                missing: 0
            }
        );
    }

    #[test]
    fn duplicate_level_is_rejected() {
        let err =
            Categorical::from_parts(vec![0], vec!["a".into(), "a".into()], &[false]).unwrap_err();
        assert_eq!(err, CatError::DuplicateLevel("a".into()));
    }

    #[test]
    fn concat_is_not_commutative() {
        let a = Categorical::from_values(&[Some("x")]);
        let b = Categorical::from_values(&[Some("y")]);
        assert_ne!(a.clone().concat(b.clone()).levels(), b.concat(a).levels());
    }
}
