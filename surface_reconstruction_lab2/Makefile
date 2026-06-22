.PHONY: install run test clean

install:
	python -m pip install -r requirements.txt

run:
	PYTHONPATH=src python -m surface_reconstruction_lab.cli --config configs/default.yaml

test:
	PYTHONPATH=src pytest -q

clean:
	rm -rf data/extracted outputs/point_clouds outputs/reconstructed_meshes outputs/metrics outputs/figures
	mkdir -p outputs/point_clouds outputs/reconstructed_meshes outputs/metrics outputs/figures
