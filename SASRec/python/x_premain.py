from dataloader import DataLoader
from preprocessor import Preprocessor

# args
dir = '/Users/admin/Documents/Soyoung/School/Paper/Code/SASRec.pytorch-main'
data_path = f'{dir}/data_raw/foursquare_archive/dataset_TSMC2014_NYC.csv'

data_loader = DataLoader(data_path)
tsmc_nyc = data_loader.load_data()
preprocessor = Preprocessor()
preprocessor.convert_tsmc_to_sasrec(tsmc_nyc, 'data/tsmc_nyc.txt')


