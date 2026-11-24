#!/bin/bash
cd "$(dirname "$0")"
MTAKE=0.43 TAG=m043 BOOST_DAY=274 BTAG=b9 WORKERS=4 nice -n 19 python3 sweep_booster_imperfect.py
MTAKE=0.43 TAG=m043 BOOST_DAY=183 BTAG=b6 WORKERS=4 nice -n 19 python3 sweep_booster_imperfect.py
MTAKE=1.0 TAG=m1 BOOST_DAY=274 BTAG=b9 WORKERS=4 nice -n 19 python3 sweep_booster_imperfect.py
