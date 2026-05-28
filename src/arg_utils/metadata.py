from __future__ import annotations

from typing import Sequence

import tskit


def _copy_populations_and_individuals(
    ts_truth: tskit.TreeSequence,
    ts_inferred: tskit.TreeSequence,
) -> tskit.TableCollection:
    truth_tables = ts_truth.dump_tables()
    tables = ts_inferred.dump_tables()

    tables.populations.clear()
    tables.populations.metadata_schema = truth_tables.populations.metadata_schema

    tables.individuals.clear()
    tables.individuals.metadata_schema = truth_tables.individuals.metadata_schema

    tables.nodes.metadata_schema = truth_tables.nodes.metadata_schema

    for pop in truth_tables.populations:
        tables.populations.add_row(metadata=pop.metadata)

    for ind in truth_tables.individuals:
        tables.individuals.add_row(
            flags=ind.flags,
            location=ind.location,
            parents=ind.parents,
            metadata=ind.metadata,
        )

    return tables


def lift_individuals_and_populations_by_hap_order(
    ts_truth: tskit.TreeSequence,
    ts_inferred: tskit.TreeSequence,
    truth_hap_nodes_in_order: Sequence[int],
) -> tskit.TreeSequence:
    tables = _copy_populations_and_individuals(ts_truth, ts_inferred)

    inf_samples = ts_inferred.samples()
    if len(truth_hap_nodes_in_order) != len(inf_samples):
        raise ValueError(
            f"Sample mismatch: truth_order={len(truth_hap_nodes_in_order)} "
            f"inferred={len(inf_samples)}"
        )

    node_pop = tables.nodes.population
    node_ind = tables.nodes.individual

    for i, inferred_node in enumerate(inf_samples):
        truth_node = int(truth_hap_nodes_in_order[i])
        node_pop[inferred_node] = ts_truth.node(truth_node).population
        node_ind[inferred_node] = ts_truth.node(truth_node).individual

    tables.nodes.population = node_pop
    tables.nodes.individual = node_ind
    return tables.tree_sequence()


def lift_individuals_and_populations_by_sample_order(
    ts_truth: tskit.TreeSequence,
    ts_inferred: tskit.TreeSequence,
) -> tskit.TreeSequence:
    if ts_truth.num_samples != ts_inferred.num_samples:
        raise ValueError(
            "Sample count mismatch: truth %d vs inferred %d"
            % (ts_truth.num_samples, ts_inferred.num_samples)
        )

    truth_samples = ts_truth.samples()
    return lift_individuals_and_populations_by_hap_order(
        ts_truth=ts_truth,
        ts_inferred=ts_inferred,
        truth_hap_nodes_in_order=truth_samples,
    )
