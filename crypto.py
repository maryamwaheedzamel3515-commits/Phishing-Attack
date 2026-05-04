from cryptography.fernet import Fernet

key = Fernet.generate_key()
print("Generated Key:", key.decode())

f = Fernet(key)
plaintext = input("Enter your plain text: ")
token1 = f.encrypt(plaintext.encode())
print("Encrypted Text:", token1.decode())

d = f.decrypt(token1)
print("Decrypted Text:", d.decode())

with open('filekey.key', 'wb') as filekey:
    filekey.write(key)

with open('filekey.key', 'rb') as filekey:
    saved_key = filekey.read()

f = Fernet(saved_key)

with open('original_file.txt', 'rb') as file:
    original = file.read()
encrypted = f.encrypt(original)

with open('encrypted_file.txt', 'wb') as encrypted_file:
    encrypted_file.write(encrypted)

with open('encrypted_file.txt', 'rb') as enc_file:
    encrypted2 = enc_file.read()

fernet = Fernet(key)
decrypted = fernet.decrypt(encrypted2)

with open('decrypted_file.txt', 'wb') as dec_file:
    dec_file.write(decrypted)
