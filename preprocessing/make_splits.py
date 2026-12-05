"""Build V1 and experimental V2 training splits with train-only price screening.
Existing V1 and test files are preserved if they match the frozen V1 split.
V2 labels are hypothetical unit conversions, not independently verified prices.
"""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

DATA = Path('data')
OUT = DATA / 'splits'
V1_FILE = DATA / 'cars_clean_v1.csv'
EXCLUDED_FILE = DATA / 'cars_excluded_price.csv'
STAT_FILE = DATA / 'price_review_statistical_local.csv'

TEST_SIZE = 0.2
RANDOM_STATE = 42
MIN_REFS = 5
MAX_DEV = 0.30
YEAR_WINDOW = 2
GROUP_COLS = ['brand', 'model', 'year', 'mileage_km',
              'region', 'color', 'transmission', 'fuel']


def group_key(df):
    # Original key retained to reproduce the original V1 split.
    cols = df[GROUP_COLS].apply(
        lambda col: col.map(lambda x: 'NA' if pd.isna(x) else str(x))
    )
    return cols.agg('|'.join, axis=1)


def comparable_group_key(df):
    # Use a common numeric representation across separately read CSVs.
    # Exact matches only: not a guarantee of physical vehicle identity.
    cols = df[GROUP_COLS].copy()
    for name in ['year', 'mileage_km']:
        cols[name] = pd.to_numeric(cols[name], errors='raise').map(
            lambda x: 'NA' if pd.isna(x) else format(float(x), '.15g')
        )
    return group_key(cols)


def check_ids(df, name):
    if df['listing_id'].isna().any() or df['listing_id'].str.strip().eq('').any() or df['listing_id'].duplicated().any():
        raise ValueError(f'{name}: missing or duplicate listing IDs')


def read_data(path):
    return pd.read_csv(path, dtype={'listing_id': str})


def verify_frozen_split(train, test):
    """Refuse to silently replace a previously saved test or train V1."""
    paths = [OUT / 'train_v1.csv', OUT / 'test.csv']
    if any(p.exists() for p in paths) and not all(p.exists() for p in paths):
        raise ValueError('Only one frozen split exists. Check your files before rerunning.')
    if all(p.exists() for p in paths):
        for path, expected in zip(paths, [train, test]):
            old = read_data(path)
            try:
                pd.testing.assert_frame_equal(old.reset_index(drop=True),
                    expected.reset_index(drop=True), check_dtype=False,
                    check_exact=False, rtol=1e-12, atol=1e-9)
            except AssertionError as exc:
                raise ValueError(f'{path} differs from the reproduced split. No outputs changed; check frozen V1 and previous splits.') from exc
        return True
    return False


def select_candidates(excluded, stat, train_v1, test):
    # Read ONLY the deterministic candidate fields, never the global status,
    # reference medians, counts, or deviations.
    proposals = stat.loc[stat['candidate_price_tnd'].notna(),
                         ['listing_id', 'candidate_price_tnd', 'candidate_rule']]
    candidates = excluded.merge(proposals, on='listing_id', how='inner',
                                validate='one_to_one')
    candidates['candidate_price_tnd'] = pd.to_numeric(
        candidates['candidate_price_tnd'], errors='raise')
    if not candidates['candidate_price_tnd'].between(3000, 500000).all():
        raise ValueError('Candidate prices outside screening limits')
    rows = []
    for _, row in candidates.iterrows():
        if (pd.isna(row['year']) or pd.isna(row['model']) or
            pd.isna(row['brand']) or row['model'] in ('Inconnu', 'Autres') or
            row['brand'] in ('Inconnu', 'Autres')):
            ref = train_v1.iloc[:0]
        else:
            ref = train_v1[(train_v1['brand'] == row['brand']) &
                           (train_v1['model'] == row['model']) &
                           ((train_v1['year'] - row['year']).abs() <= YEAR_WINDOW)]
        rows.append({'ref_median': ref['price_tnd'].median() if len(ref) >= MIN_REFS else float('nan'),
                     'ref_count': len(ref),
                     'reference_listing_ids': ';'.join(ref['listing_id'])})
    refs = pd.DataFrame(rows, columns=['ref_median', 'ref_count', 'reference_listing_ids'])
    candidates = pd.concat([candidates.reset_index(drop=True), refs], axis=1)
    candidates['ref_median'] = pd.to_numeric(candidates['ref_median'], errors='raise')
    candidates['rel_dev'] = ((candidates['candidate_price_tnd'] - candidates['ref_median']).abs() / candidates['ref_median'])
    candidates['accepted'] = candidates['rel_dev'].le(MAX_DEV)
    # Only group identifiers/features from test are used here, never test prices.
    candidates['test_group_overlap'] = comparable_group_key(candidates).isin(set(comparable_group_key(test)))
    candidates['included_in_train_v2'] = candidates['accepted'] & ~candidates['test_group_overlap']
    candidates['selection_reason'] = 'deviation_above_30pct'
    candidates.loc[candidates['ref_count'] < MIN_REFS, 'selection_reason'] = 'insufficient_training_references'
    candidates.loc[candidates['accepted'], 'selection_reason'] = 'accepted_experimental'
    candidates.loc[candidates['accepted'] & candidates['test_group_overlap'], 'selection_reason'] = 'excluded_test_group_overlap'
    return candidates


def main():
    v1 = read_data(V1_FILE)
    check_ids(v1, 'V1')
    if not v1['price_tnd'].between(3000, 500000).all():
        raise ValueError('Invalid V1 prices')
    v1['price_corrected'] = 0
    gss = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    train_idx, test_idx = next(gss.split(v1, groups=group_key(v1)))
    train_v1 = v1.iloc[train_idx].copy()
    test = v1.iloc[test_idx].copy()
    frozen = verify_frozen_split(train_v1, test)

    excluded = read_data(EXCLUDED_FILE)
    stat = pd.read_csv(STAT_FILE, dtype={'listing_id': str},
                       usecols=['listing_id', 'candidate_price_tnd', 'candidate_rule'])
    check_ids(excluded, 'Excluded')
    check_ids(stat, 'Candidate proposals')
    if set(excluded['listing_id']) & set(v1['listing_id']):
        raise ValueError('Excluded file overlaps V1')
    candidates = select_candidates(excluded, stat, train_v1, test)
    extra = candidates.loc[candidates['included_in_train_v2']].copy()
    extra['price_tnd'] = extra['candidate_price_tnd']
    extra['price_corrected'] = 1
    extra = extra[v1.columns]
    train_v2 = pd.concat([train_v1, extra], ignore_index=True)

    check_ids(train_v2, 'Train V2')
    if set(test['listing_id']) & set(train_v2['listing_id']):
        raise ValueError('ID overlap between train and test')
    if set(comparable_group_key(test)) & set(comparable_group_key(train_v2)):
        raise ValueError('Group overlap between train and test')
    if test['price_corrected'].ne(0).any():
        raise ValueError('Corrected price in test')
    used_refs = {i for s in candidates['reference_listing_ids'] for i in s.split(';') if i}
    if not used_refs.issubset(set(train_v1['listing_id'])):
        raise ValueError('Non-training reference used')

    OUT.mkdir(parents=True, exist_ok=True)
    if not frozen:
        train_v1.to_csv(OUT / 'train_v1.csv', index=False, encoding='utf-8-sig')
        test.to_csv(OUT / 'test.csv', index=False, encoding='utf-8-sig')
    candidates.to_csv(OUT / 'v2_selection_train_only.csv', index=False, encoding='utf-8-sig')
    train_v2.to_csv(OUT / 'train_v2.csv', index=False, encoding='utf-8-sig')

    print('Candidates examined:', len(candidates))
    print('With >= 5 training references:', int(candidates['ref_median'].notna().sum()))
    print('Accepted (deviation <= 30%):', int(candidates['accepted'].sum()))
    print('Accepted but dropped as test look-alikes:', int((candidates['accepted'] & candidates['test_group_overlap']).sum()))
    print('Train V1:', train_v1.shape)
    print('Train V2:', train_v2.shape, f'(+{len(extra)} experimental prices)')
    print('Test    :', test.shape)
    print('Frozen V1 and test:', 'verified and unchanged' if frozen else 'created')
    print('All price references belong to Train V1.')
    print('Saved in', OUT)


if __name__ == '__main__':
    main()
