
"""Orchestrator to train models for both Bengaluru and Mumbai.

This script calls the city-specific trainers once each and writes the
artifacts into the `models/` directory with the filenames `bengaluru_models.pkl`
and `mumbai_models.pkl` so `app.py` can load them.

Usage:
  python train.py --quick   # short training for CI / quick validation
  python train.py          # full training (may take longer)
"""
import os
import argparse
from train_bengaluru import train_city as train_bengaluru_city
from train_mumbai import train_city as train_mumbai_city


def main(quick=False):
  # Bengaluru
  beng_csv = 'Bengaluru_House_Data.csv'
  beng_out = os.path.join('models', 'bengaluru_models.pkl')
  ok1 = train_bengaluru_city(beng_csv, beng_out, quick=quick, city_name='Bengaluru')

  # Mumbai
  mum_csv = 'Mumbai_house_prices.csv'
  mum_out = os.path.join('models', 'mumbai_models.pkl')
  ok2 = train_mumbai_city(mum_csv, mum_out, quick=quick, city_name='Mumbai')

  if ok1 and ok2:
    print('Training completed for both Bengaluru and Mumbai.')
    return 0
  if not ok1 and not ok2:
    print('Training failed for both cities.')
    return 2
  if not ok1:
    print('Training completed for Mumbai but failed for Bengaluru.')
    return 3
  print('Training completed for Bengaluru but failed for Mumbai.')
  return 4


if __name__ == '__main__':
  p = argparse.ArgumentParser()
  p.add_argument('--quick', action='store_true')
  args = p.parse_args()
  exit_code = main(quick=args.quick)
  # use exit for automation-friendly behavior
  import sys
  sys.exit(exit_code)
