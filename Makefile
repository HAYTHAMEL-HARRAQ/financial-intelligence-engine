.PHONY: install demo run test evaluate dashboard docker

install:
	pip install -r requirements.txt

demo:            ## offline run on the fictional sample market
	python -m finintel demo

run:             ## live run on FIE_TICKERS
	python -m finintel run

test:
	python -m pytest -q

evaluate:        ## detector benchmark on planted anomalies
	python -m finintel evaluate --seeds 20 --out docs/benchmark.json

dashboard:
	streamlit run dashboard/app.py

docker:
	docker build -t finintel . && docker run --rm -p 8501:8501 -v $$PWD/data:/app/data finintel
