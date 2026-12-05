"""Audit missing numerical fields in the conservative Tayara dataset.
No price or feature is modified. Candidates are not confirmed values.
Run: python preprocessing/numeric_validation.py
"""
import argparse
from decimal import Decimal, InvalidOperation
from pathlib import Path
import re
import tempfile
import pandas as pd


def number(value):
    text = re.sub(r'\s+', '', str(value)).replace(',', '.')
    try:
        result = Decimal(text)
        return result if result.is_finite() else None
    except InvalidOperation:
        return None


def mileage_candidate(value, year, condition):
    n = number(value)
    if n is None:
        return None, 'missing_or_unparseable'
    if n < 0:
        return None, 'negative_mileage'
    if n == 0:
        return None, 'zero_requires_confirmation'
    if n < 1000:
        # Fixed screening bounds, not proof of the unit.
        if n >= 10 and 1000 <= n * 1000 <= 600000:
            return float(n * 1000), 'possible_thousands_km'
        return None, 'low_mileage_ambiguous'
    if n > 600000:
        return None, 'above_screening_limit'
    if n == n.to_integral_value():
        return float(n), 'possible_numeric_format_issue'
    return None, 'ambiguous_mileage_format'


def year_candidate(value, reference_year):
    text = str(value).strip()
    if not text:
        return None, 'missing_year'
    match = re.fullmatch(r'(0?[1-9]|1[0-2])[./-](\d{4})', text)
    if match:
        y = int(match.group(2))
        if 1950 <= y <= reference_year:
            return y, 'possible_month_year_format'
    n = number(text)
    if n is not None and n == n.to_integral_value() and 1950 <= n <= reference_year:
        return int(n), 'possible_numeric_format_issue'
    return None, 'ambiguous_or_invalid_year'


def fiscal_candidate(value):
    n = number(value)
    if n is None:
        return None, 'missing_or_unparseable'
    # Project screening rule only; high values can be legitimate.
    if n == n.to_integral_value() and 1 <= n <= 50:
        return int(n), 'possible_numeric_format_issue'
    return None, 'outside_screening_range_or_noninteger'


def audit(raw_path, clean_path, output_path, reference_year):
    raw = pd.read_csv(raw_path, dtype=str, keep_default_na=False, encoding='utf-8-sig')
    clean = pd.read_csv(clean_path, dtype={'listing_id': str}, encoding='utf-8-sig')
    raw_required = {'listing_id', 'brand', 'model', 'year', 'mileage_raw', 'fiscal_power', 'condition'}
    clean_required = {'listing_id', 'price_tnd', 'mileage_km', 'year', 'fiscal_power', 'vehicle_age'}
    for frame, cols, name in [(raw, raw_required, 'raw'), (clean, clean_required, 'clean')]:
        if not cols.issubset(frame.columns):
            raise ValueError(f'{name}: missing columns {sorted(cols - set(frame.columns))}')
        if frame['listing_id'].isna().any() or frame['listing_id'].astype(str).str.strip().eq('').any() or frame['listing_id'].duplicated().any():
            raise ValueError(f'{name}: listing IDs must be nonempty and unique')
    if not clean['listing_id'].isin(raw['listing_id']).all():
        raise ValueError('Some clean IDs are absent from raw dataset')
    if not pd.to_numeric(clean['price_tnd'], errors='coerce').between(3000, 500000).all():
        raise ValueError('Clean prices do not satisfy the original screening rule')
    raw = raw.set_index('listing_id')
    fields = ['listing_id', 'brand', 'model', 'raw_year', 'field', 'raw_value', 'candidate_value', 'reason', 'decision', 'verified_value', 'evidence_note']
    rows = []
    for _, item in clean.iterrows():
        original = raw.loc[item['listing_id']]
        for field, source in [('mileage_km', 'mileage_raw'), ('year', 'year'), ('fiscal_power', 'fiscal_power')]:
            if pd.notna(item[field]):
                continue
            value = original[source]
            if field == 'mileage_km':
                candidate, reason = mileage_candidate(value, original['year'], original['condition'])
            elif field == 'year':
                candidate, reason = year_candidate(value, reference_year)
            else:
                candidate, reason = fiscal_candidate(value)
            rows.append({'listing_id': item['listing_id'], 'brand': original['brand'], 'model': original['model'], 'raw_year': original['year'], 'field': field, 'raw_value': value, 'candidate_value': candidate, 'reason': reason, 'decision': 'pending', 'verified_value': '', 'evidence_note': ''})
    review = pd.DataFrame(rows, columns=fields)
    output = Path(output_path)
    if output.resolve() in {Path(raw_path).resolve(), Path(clean_path).resolve()}:
        raise ValueError('Output must not overwrite the datasets')
    if output.exists():
        raise FileExistsError(f'{output} already exists. Use --output with a new filename to preserve prior review.')
    output.parent.mkdir(parents=True, exist_ok=True)
    review.to_csv(output, index=False, encoding='utf-8-sig')
    print(f'Conservative dataset: {len(clean)} rows')
    print(f'Numerical cells for review: {len(review)} | Unique listings: {review.listing_id.nunique()}')
    for field in ['mileage_km', 'year', 'fiscal_power']:
        subset = review[review.field.eq(field)]
        print(f'\n{field}: {len(subset)} missing | {subset.candidate_value.notna().sum()} candidates')
        print(subset.reason.value_counts().to_string() if len(subset) else 'None')
    print(f'\nReview CSV: {output}')
    print('No prices or features modified. All candidates remain unverified.')
    print('vehicle_age is not reviewed independently: recompute from year after any verified correction.')
    return review


def self_test():
    assert mileage_candidate('174', '2012', '')[0] == 174000
    assert mileage_candidate('58.000', '2023', '')[0] == 58000
    assert mileage_candidate('0', '2026', 'Nouveau')[0] is None
    assert mileage_candidate('-130', '', '')[0] is None
    assert mileage_candidate('111111100', '', '')[0] is None
    assert year_candidate('09.2022', 2026)[0] == 2022
    assert year_candidate('2222', 2026)[0] is None
    assert year_candidate('2021.7', 2026)[0] is None
    assert fiscal_candidate('4.00')[0] == 4
    assert fiscal_candidate('767887788778')[0] is None
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp)
        raw = pd.DataFrame([{'listing_id':'a', 'brand':'Test', 'model':'Car', 'year':'09.2022', 'mileage_raw':'174', 'fiscal_power':'4.00', 'condition':'Avec kilométrage'}])
        clean = pd.DataFrame([{'listing_id':'a', 'price_tnd':45000, 'year':None, 'mileage_km':None, 'fiscal_power':None, 'vehicle_age':None}])
        raw.to_csv(p/'raw.csv', index=False)
        clean.to_csv(p/'clean.csv', index=False)
        before = (p/'clean.csv').read_bytes()
        review = audit(p/'raw.csv', p/'clean.csv', p/'review.csv', 2026)
        assert len(review) == 3 and review.candidate_value.notna().all()
        assert (p/'clean.csv').read_bytes() == before
    print('\nSelf-test passed (synthetic data only).')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', default='data/cars_dataset.csv')
    parser.add_argument('--clean', default='data/cars_clean_v1.csv')
    parser.add_argument('--output', default='data/numeric_review.csv')
    parser.add_argument('--reference-year', type=int, default=2026)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        audit(args.raw, args.clean, args.output, args.reference_year)
