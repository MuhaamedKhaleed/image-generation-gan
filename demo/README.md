# Demo app

Streamlit front-end for the trained generator, deployed at https://fashion-dcgan-garment-demo.streamlit.app/
Weights and report: https://huggingface.co/muhamedkhaleed/fashion-dcgan

Run it locally from the repository root:

```sh
pip install -e .                         # this project, for the `local_gan` package the app imports
pip install -r demo/requirements.txt
streamlit run demo/app.py
```
