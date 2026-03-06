"""
utils.py
Assists with reading/writing bytes
"""
import base64

def write_data(filename:str, data:bytes):
    """
    Encode bytes to base64 and write encrypted data to file.
    """
    with open(filename, 'wb') as file:
        file.write(base64.b64encode(data))

def read_data(filename:str) -> bytes:
    """
    Read base64-encoded data from encrypted file and convert it to bytes.
    """
    with open(filename, 'rb') as file:
        return base64.b64decode(file.read())