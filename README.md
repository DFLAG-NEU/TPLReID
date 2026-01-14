# TPLReID
Implementation of our [TP-LReID: Lifelong person re-identification using text prompts](https://www.sciencedirect.com/science/article/pii/S0031320325009872) in Pattern Recognition(2025) by Zhaoshuo Liu, Zhiwei Guo, Chaolu Feng, Wei Li, Kun Yu, Jun Hu, and Jinzhu Yang.

# Install
## Enviornment
conda create -n creid python=3.7  
source activate creid  
conda install pytorch==1.5.0 torchvision==0.6.0 cudatoolkit=10.0 -c pytorch  
conda install opencv  
pip install Cython sklearn numpy prettytable easydict tqdm matplotlib  

## Dataset prepration
Please follow [Torchreid_Dataset_Doc](https://kaiyangzhou.github.io/deep-person-reid/datasets.html) to download datasets and unzip them to your data path (we refer to 'machine_dataset_path' in train_test.py). Alternatively, you could download some of never-seen domain datasets in [DualNorm](https://github.com/BJTUJia/person_reID_DualNorm).

## Train & Test
python train.py

# Citation
@article{liu2025tp,
  title={TP-LReID: Lifelong person re-identification using text prompts},
  author={Liu, Zhaoshuo and Guo, Zhiwei and Feng, Chaolu and Li, Wei and Yu, Kun and Hu, Jun and Yang, Jinzhu},
  journal={Pattern Recognition},
  pages={112326},
  year={2025},
  publisher={Elsevier}
}

