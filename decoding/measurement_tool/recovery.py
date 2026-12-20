"""Paired recovery metrics. Frozen D1 fields are used only with explicit verified definitions."""

import csv
import json

import numpy as np
from scipy.stats import wilcoxon

from metrics_v11 import MAXH_MODES, METRICS


def reconcile_reference(path, results, provenance, verified, settings_sha256=None):
    with path.open(encoding='utf-8-sig', newline='') as f:
        items = list(csv.DictReader(f))
    rows = {row['case']: row for row in items}
    if not items or len(rows) != len(items) or any(row['case'] not in rows for row in results):
        raise ValueError('Reference requires a unique row for each evaluated case')
    if any(rows[row['case']].get('height_domain', '').upper() != row['height_domain'] for row in results):
        raise ValueError('Reference height_domain disagrees with the evaluated case manifest')
    manifests = path.with_name(path.stem + '_manifest.json')
    if manifests.is_file():
        reference = json.loads(manifests.read_text(encoding='utf-8-sig'))
    else:
        reference = {}
    if reference.get('method_version') == '1.1.0':
        if settings_sha256 is not None and reference['settings_sha256'] != settings_sha256:
            raise ValueError('v1.1 reference and predictions must use the same locked settings')
        input_rows = {row['case']: row for row in reference['input_cases']}
        for row in provenance:
            before = input_rows[row['case']]
            if any(row[key] != before[key] for key in ('grid_shape', 'site_grid_sha256')):
                raise ValueError(f"{row['case']} does not use the same site grid as the reference")
            if row['site_source'] == 'D1_bbox' and row['masks']['D1_raw']['sha256'] != before['masks']['D1_raw']['sha256']:
                raise ValueError(f"{row['case']} does not use the same D1 raw reference")
            if row['encoding'] != before['encoding'] and (
                row['plaza_protocol'] != before['plaza_protocol'] or row['plaza_protocol'] not in ('automatic', 'blind')
            ):
                raise ValueError(f"{row['case']} requires the same automatic or blind plaza protocol")
        verified = METRICS if verified is None else verified
    elif verified is None:
        raise ValueError('Original D1 tables require --verified-metrics. Give each verified MaxH/TPI column its matching suffix.')
    if not set(verified) <= set(items[0]):
        raise ValueError('A requested verified metric is missing. Unqualified MaxH/TPI cannot be mapped automatically.')
    return rows, verified


def recovery_rows(reference, predictions, metrics, full=False):
    records = []
    for domain in ('LOW', 'HIGH', 'ALL'):
        cohort = [row for row in predictions if domain == 'ALL' or row['height_domain'] == domain]
        if not cohort:
            continue
        for name in metrics:
            pairs = [(reference[row['case']][name], row[name]) for row in cohort if row[name] not in ('', None)
                     and reference[row['case']][name] not in ('', None)]
            values = np.asarray(pairs, dtype=float).reshape(-1, 2)
            if not np.isfinite(values).all():
                raise ValueError(f'Nonfinite {name} in reference or predictions')
            x, y = values.T
            row = dict(height_domain=domain, metric=name, n_cases=len(cohort), n_valid=len(x), mae=None, nmae_pct=None, ccc=None)
            if full:
                row.update(wilcoxon_p=None, w1=None, nw1=None, paired_w1_permutation_p=None)
            if x.size:
                difference = y - x
                iqr = np.diff(np.quantile(x, [.25, .75]))[0]
                mae = abs(difference).mean()
                denominator = x.var() + y.var() + (x.mean() - y.mean()) ** 2
                row.update(mae=mae, nmae_pct=100 * mae / iqr if iqr else None,
                           ccc=2 * ((x-x.mean()) * (y-y.mean())).mean() / denominator if denominator else None)
                if full:
                    w1 = abs(np.sort(x)-np.sort(y)).mean()
                    swapped = np.random.default_rng(42).integers(0, 2, size=(10_000, len(x))).astype(bool)
                    w1_null = abs(np.sort(np.where(swapped, y, x), axis=1) - np.sort(np.where(swapped, x, y), axis=1)).mean(axis=1)
                    row.update(wilcoxon_p=wilcoxon(difference).pvalue if np.any(difference) else 1.0,
                               w1=w1, nw1=w1 / iqr if iqr else None,
                               paired_w1_permutation_p=(1 + np.count_nonzero(w1_null >= w1 - 1e-12)) / (1 + len(w1_null)))
            records.append(row)
    if not full:
        return records
    adjusted = []
    for domain in ('LOW', 'HIGH', 'ALL'):
        domain_rows = [row for row in records if row['height_domain'] == domain]
        modes = [mode for mode in MAXH_MODES if any(row['metric'].endswith('_'+mode) for row in domain_rows)] or ['common']
        for mode in modes:
            chosen = [dict(maxh_mode=mode, **row) for row in domain_rows
                      if row['metric'].rsplit('_', 1)[-1] not in MAXH_MODES or row['metric'].endswith('_'+mode)]
            for test in ('wilcoxon_p', 'paired_w1_permutation_p'):
                order = sorted((row for row in chosen if row[test] is not None), key=lambda row: row[test])
                highest = 0.0
                for index, row in enumerate(order):
                    highest = max(highest, min(1.0, (len(order) - index) * row[test]))
                    row[test+'_holm'] = highest
                for row in chosen:
                    row.setdefault(test+'_holm', None)
            adjusted.extend(chosen)
    return adjusted
