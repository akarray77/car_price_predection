"""Descriptive price screening only. Does not approve or change any price."""
import argparse
import re
import unicodedata
from pathlib import Path
import pandas as pd
import numpy as np

def key(s):
    s = ''.join(c for c in unicodedata.normalize('NFKD', s.casefold())
                if not unicodedata.combining(c))
    return re.sub(r'[^a-z0-9]+', '', s)

def num(s):
    return pd.to_numeric(s.str.replace(r'\s+', '', regex=True), errors='coerce')

def run(raw_path, review_path, output_path):
    r = pd.read_csv(raw_path, dtype=str, keep_default_na=False)
    v = pd.read_csv(review_path, dtype=str, keep_default_na=False)
    if any(d.listing_id.eq('').any() or d.listing_id.duplicated().any() for d in (r,v)):
        raise ValueError('Missing or duplicate listing IDs')
    cols = list(r.columns)
    r['p'] = num(r.price_raw_tnd)
    r['y'] = num(r.year)
    r['km'] = num(r.mileage_raw)
    r['bk'] = r.brand.map(key)
    r['mk'] = r.model.map(key)
    r['mk'] = [m[len(b):] if b and m.startswith(b) and len(m)>len(b) else m
               for b,m in zip(r.bk,r.mk)]
    in_range = r.p.between(3000,500000)
    if set(v.listing_id) != set(r.loc[~in_range,'listing_id']):
        raise ValueError('Review IDs do not match flagged raw IDs')
    if not (v.set_index('listing_id').price_raw_tnd ==
            r.set_index('listing_id').loc[v.listing_id,'price_raw_tnd']).all():
        raise ValueError('Raw prices do not match')
    ref = r[in_range & r.y.between(1950,2026) & (r.y%1==0)
            & ~r.bk.isin(['autres','']) & ~r.mk.isin(['autres',''])].drop_duplicates(
                subset=[c for c in cols if c not in ('listing_id','scraped_at_utc')]).copy()
    review = v.merge(r[['listing_id','bk','mk','y','km','fuel','transmission']],
                     on='listing_id',validate='one_to_one')
    review['cand'] = num(review.candidate_price_tnd)

    def assess(row):
        empty = (np.nan,np.nan,np.nan,np.nan)
        if pd.isna(row.cand):
            return ('no_candidate','',0,*empty,'')
        if not (1950<=row.y<=2026 and row.y%1==0) or row.bk in ('','autres') or row.mk in ('','autres'):
            return ('insufficient_reference','invalid_year_or_generic_model',0,*empty,'')
        g = ref[(ref.bk==row.bk)&(ref.mk==row.mk)&(abs(ref.y-row.y)<=2)]
        tier = 'brand_model_year_pm2'
        if 1000<=row.km<=600000 and row.fuel and row.transmission:
            strict = g[(g.fuel==row.fuel)&(g.transmission==row.transmission)
                       &g.km.between(1000,600000)&(abs(g.km-row.km)<=max(50000,.4*row.km))]
            if len(strict)>=5:
                g = strict
                tier = 'plus_fuel_transmission_mileage'
        ids = ';'.join(g.listing_id)
        if len(g)<5:
            return ('insufficient_reference',tier,len(g),*empty,ids)
        med = g.p.median()
        dev = abs(row.cand-med)/med
        status = 'close_to_reference' if dev<=.30 else 'moderate_deviation' if dev<=.60 else 'large_deviation'
        return (status,tier,len(g),med,g.p.quantile(.25),g.p.quantile(.75),dev*100,ids)
    fields = ['statistical_status','reference_rule','reference_count','reference_median_tnd',
              'reference_q1_tnd','reference_q3_tnd','relative_deviation_pct','reference_listing_ids']
    res = pd.DataFrame([assess(row) for row in review.itertuples()],columns=fields)
    out = pd.concat([v,res],axis=1)
    priorities = {'close_to_reference':1,'moderate_deviation':2,'insufficient_reference':3,
                  'large_deviation':4,'no_candidate':5}
    out['review_priority'] = out.statistical_status.map(priorities)
    out = out.sort_values(['review_priority','relative_deviation_pct','listing_id'])
    if output_path.resolve() in (raw_path.resolve(),review_path.resolve()):
        raise ValueError('Output must be a separate file')
    output_path.parent.mkdir(parents=True,exist_ok=True)
    out.to_csv(output_path,index=False,encoding='utf-8-sig',mode='x',float_format='%.4f')
    print(f'Raw records: {len(r)} | Reference records: {len(ref)} | Reviewed: {len(out)}')
    print(out.statistical_status.value_counts().to_string())
    print('No prices or review decisions changed.')
    print(f'Output: {output_path}')

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=Path('data/cars_dataset.csv'))
    p.add_argument('--review',type=Path,default=Path('data/price_review.csv'))
    p.add_argument('--output',type=Path,default=Path('data/price_review_statistical.csv'))
    a=p.parse_args()
    run(a.input,a.review,a.output)
