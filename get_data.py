import urllib.request
import zipfile
import os

def download_dataset():
    # Notice the URL now points to 'futures/um' instead of 'spot'
    filename = "BTCUSDT-bookTicker-2024-01-01.zip"
    url = f"https://data.binance.vision/data/futures/um/daily/bookTicker/BTCUSDT/{filename}"
    
    raw_dir = os.path.join("data", "raw")
    os.makedirs(raw_dir, exist_ok=True)
    zip_path = os.path.join(raw_dir, filename)
    
    print("Downloading BTC Futures tick data. This might take a few minutes...")
    
    try:
        urllib.request.urlretrieve(url, zip_path)
        print("Download complete! Unzipping...")
        
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(raw_dir)
            
        os.remove(zip_path)
        csv_file = zip_path.replace('.zip', '.csv')
        
        print(f"Success. Your data is ready at: {csv_file}")
        
    except Exception as e:
        print(f"Something went wrong: {e}")

if __name__ == "__main__":
    download_dataset()