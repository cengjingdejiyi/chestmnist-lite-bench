.PHONY: install smoke m0 m1 matrix mapping report demo test clean

install:
	pip install -r requirements.txt -r requirements-dev.txt

smoke:
	python -m src.train --config configs/smoke.yaml

m0:
	python -m src.train --config configs/m0_frozen.yaml

m1:
	python -m src.train --config configs/m1_laststage.yaml

matrix:
	python scripts/run_matrix.py --configs configs/m0_frozen.yaml configs/m1_laststage.yaml --seeds 0 1 2

mapping:
	python -m src.mapping --csv data/Data_Entry_2017.csv --npz data/chestmnist.npz

report:
	python -m src.report

demo:
	python -m src.demo --run results/m1_laststage_s0

test:
	python -m pytest -q

clean:
	python -c "import shutil,pathlib;[shutil.rmtree(p) for p in ('results','demo') if pathlib.Path(p).exists()]"
