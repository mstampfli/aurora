//! A JOB'S IMPLEMENTATIONS MUST PARTITION THE ENTITIES THEY SELECT.
//!
//! One implementation per job is the rule; a second is legal only when the SHAPE
//! of the computation differs - different equations, a different step count,
//! different components touched - and only when the split has a checkable
//! boundary. This is that check.
//!
//! Take the capability components a job's systems filter on, take every
//! combination of them, and ask how many of the job's systems select an entity
//! carrying exactly that combination. The answer has to be one:
//!
//! - **none** is a gap: an entity with that combination is handled by nothing,
//!   and the job silently does not happen to it.
//! - **more than one** is the fork the rule bans: two implementations both claim
//!   the entity, they agree today, and one of them is corrected later.
//!
//! `+Walker` beside `!Walker` partitions. `+Walker` beside `+Flyer` does not: an
//! entity with both is claimed twice and an entity with neither is dropped.
//!
//! # Why this refuses rather than warns
//!
//! The near-duplicate check in the same list is explicitly "warn, don't fail",
//! because high AST similarity is a judgement. This one is not a judgement: the
//! rule says "exactly one matching system per combination, ALWAYS", and a second
//! implementation is legal only "with a checkable boundary". Failing this check
//! IS the boundary being uncheckable, which puts the code at the rung the design
//! bans.
//!
//! # What it deliberately does not do
//!
//! **A job with ONE implementation is not checked.** The test exists for the case
//! of a second machine selected by component presence; with one machine there is
//! no partition to verify, and demanding one would report every job whose single
//! system happens to carry a filter - `+Flyer` alone is not a gap, it is a job
//! that applies to flyers.
//!
//! **The filters are the system's OWN queries, not everything it can reach.** A
//! helper shared between jobs queries what IT needs, and folding that in would
//! invent capability components that are no part of this job's split.

use std::collections::{BTreeMap, BTreeSet};

use aurora_ast::{ItemKind, Module, QTerm};
use aurora_diag::Diagnostic;
use aurora_span::Span;

/// A job's implementations do not partition the entities they select.
pub const E_PARTITION: &str = "E0215";

/// How many capability components a job may have before the powerset is refused
/// rather than walked.
///
/// The cost is 2^N by construction and the design says so. Sixteen is 65536
/// combinations, which is nothing; past that the check REPORTS that it did not
/// run, because a check that silently skips is worse than no check - the reader
/// would take the silence for a pass.
const MAX_CAPABILITIES: usize = 16;

/// What a system declares it selects: components it must have, and must not.
struct Filter {
    system: String,
    with: BTreeSet<String>,
    without: BTreeSet<String>,
    span: Span,
}

impl Filter {
    /// Does this system select an entity carrying `subset` PLUS the job's
    /// common subject?
    ///
    /// `common` is the set every implementation requires - what the job is
    /// ABOUT - so an entity being considered at all is assumed to carry it.
    /// Folding it into the powerset instead would invent combinations the job
    /// never speaks about ("a mover with no Motion") and report them as gaps.
    fn matches(&self, subset: &BTreeSet<&str>, common: &BTreeSet<String>) -> bool {
        self.with
            .iter()
            .all(|c| common.contains(c) || subset.contains(c.as_str()))
            && self.without.iter().all(|c| !subset.contains(c.as_str()))
    }
}

/// A combination, as a reader would say it out loud.
///
/// `total` is how many capability components the job filters on AT ALL, and it
/// changes what the empty combination means. With capabilities in play, the empty
/// one is an entity carrying none of them. With NO capabilities anywhere - two
/// implementations that both select unconditionally, which is the commonest way a
/// job ends up with two - the empty combination is simply every entity, and
/// saying "an entity with none of them" would name a set the program never
/// mentions.
fn render(subset: &BTreeSet<&str>, total: usize) -> String {
    if total == 0 {
        "every entity".to_string()
    } else if subset.is_empty() {
        "an entity with none of them".to_string()
    } else {
        format!(
            "an entity with {}",
            subset.iter().copied().collect::<Vec<_>>().join(" + ")
        )
    }
}

pub(crate) fn check_partition(module: &Module, diags: &mut Vec<Diagnostic>) {
    let mut jobs: BTreeMap<String, Vec<Filter>> = BTreeMap::new();
    for item in &module.items {
        let ItemKind::System(s) = &item.kind else {
            continue;
        };
        let Some((job, _)) = aurora_ast::job_of(s) else {
            continue;
        };
        let mut with = BTreeSet::new();
        let mut without = BTreeSet::new();
        for q in crate::walk::queries_in_block(&s.body) {
            for t in &q.terms {
                match t {
                    // READING A COMPONENT IS A FILTER. `query<&mut Boss>` selects
                    // ONLY entities carrying `Boss` - the constraint is the same
                    // as `+Boss`, written differently. Counting only `+`/`!` made
                    // the check blind to every partition the game actually uses:
                    // a creature system bound `&Boss`, a player system bound
                    // `&Player`, and both were reported as claiming every entity.
                    QTerm::With(p) | QTerm::Read(p) | QTerm::Write(p) => {
                        with.insert(p.joined());
                    }
                    QTerm::Without(p) => {
                        without.insert(p.joined());
                    }
                    // `Entity` is not a component, and an OPTIONAL term
                    // constrains nothing - an entity is selected whether it has
                    // the component or not, so it cannot partition anything.
                    QTerm::Entity | QTerm::OptRead(_) | QTerm::OptWrite(_) => {}
                }
            }
        }
        jobs.entry(job).or_default().push(Filter {
            system: s.name.name.clone(),
            with,
            without,
            span: s.name.span,
        });
    }

    for (job, systems) in &jobs {
        // One implementation is not a partition question. See the module doc.
        if systems.len() < 2 {
            continue;
        }
        // What every implementation requires is the job's SUBJECT, not a
        // capability that distinguishes them. Leaving it in the powerset would
        // ask about entities the job does not address at all.
        let common: BTreeSet<String> = systems
            .iter()
            .map(|f| f.with.clone())
            .reduce(|a, b| a.intersection(&b).cloned().collect())
            .unwrap_or_default();
        let caps: BTreeSet<String> = systems
            .iter()
            .flat_map(|f| f.with.iter().chain(f.without.iter()).cloned())
            .filter(|c| !common.contains(c))
            .collect();
        let caps: Vec<&str> = caps.iter().map(|s| s.as_str()).collect();

        if caps.len() > MAX_CAPABILITIES {
            diags.push(
                Diagnostic::error(format!(
                    "`job({job})` filters on {} capability components, and the partition \
                     was NOT checked",
                    caps.len()
                ))
                .with_code(E_PARTITION)
                .primary(systems[0].span, "too many combinations to enumerate")
                .note(format!(
                    "the check walks every combination, which is 2^N; past {MAX_CAPABILITIES} \
                     it says so rather than passing in silence"
                )),
            );
            continue;
        }

        let mut gap: Option<(String, Vec<String>)> = None;
        let mut overlap: Option<(String, Vec<String>)> = None;
        let (mut gaps, mut overlaps) = (0usize, 0usize);
        for mask in 0u32..(1u32 << caps.len()) {
            let subset: BTreeSet<&str> = caps
                .iter()
                .enumerate()
                .filter(|(i, _)| mask & (1 << i) != 0)
                .map(|(_, c)| *c)
                .collect();
            let hit: Vec<&Filter> = systems
                .iter()
                .filter(|f| f.matches(&subset, &common))
                .collect();
            match hit.len() {
                1 => {}
                0 => {
                    gaps += 1;
                    gap.get_or_insert_with(|| (render(&subset, caps.len()), Vec::new()));
                }
                _ => {
                    overlaps += 1;
                    overlap.get_or_insert_with(|| {
                        (
                            render(&subset, caps.len()),
                            hit.iter().map(|f| f.system.clone()).collect(),
                        )
                    });
                }
            }
        }

        if let Some((who, claimants)) = overlap {
            diags.push(
                Diagnostic::error(format!(
                    "`job({job})` claims {who} in {} of its systems",
                    claimants.len()
                ))
                .with_code(E_PARTITION)
                .primary(systems[0].span, "these implementations overlap")
                .note(format!("both select it: {}", claimants.join(", ")))
                .note(format!(
                    "{overlaps} combination(s) are claimed more than once - two \
                     implementations that agree today and drift later is the fork this \
                     rule exists to stop"
                )),
            );
        }
        if let Some((who, _)) = gap {
            diags.push(
                Diagnostic::error(format!("`job({job})` handles {who} in none of its systems"))
                    .with_code(E_PARTITION)
                    .primary(systems[0].span, "these implementations leave a gap")
                    .note(format!(
                        "{gaps} combination(s) are selected by nothing, so the job silently \
                         does not happen to those entities"
                    )),
            );
        }
    }
}
