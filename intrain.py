"""Entry point to train models for both Bengaluru and Mumbai.

This file is intentionally small: running it will train models for both
datasets by invoking `train_bengaluru.train_city`. Use --quick for a short
validation run.
"""
import os
import argparse
from train_bengaluru import train_city


def main(quick=False):
    print('Starting training for both cities. quick=', quick)
    beng_csv = 'Bengaluru_House_Data.csv'
    beng_out = os.path.join('models', 'bengaluru_models.pkl')
    train_city(beng_csv, beng_out, quick=quick, city_name='Bengaluru')

    mum_csv = 'Mumbai_house_prices.csv'
    mum_out = os.path.join('models', 'mumbai_models.pkl')
    train_city(mum_csv, mum_out, quick=quick, city_name='Mumbai')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--quick', action='store_true', help='Run a shorter, quick training')
    args = p.parse_args()
    main(quick=args.quick)
