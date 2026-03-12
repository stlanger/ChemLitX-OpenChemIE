# SETUP guide for OpenChemIE

conda create -y -n "openchemie" "python=3.9"
conda activate openchemie

conda install pytorch pytorch-cuda=11.8 -c pytorch -c nvidia 
cd /home/dev/git/cds/chemlitx-openchemie
pip install --editable .

pip install --force-reinstall "numpy<2"


pip uninstall -y transformers accelerate
pip install "transformers==4.30.2" "accelerate<0.24"  # example pin set




pip install ipywidgets ipykernel
python -m ipykernel install --user --name "openchemie" --display-name "Python (openchemie)"
pip instsll flask_cors flask






# using a new pytorch version:

pip install -e . --no-deps
pip install "torch>=2.1" "transformers>=<some version>"