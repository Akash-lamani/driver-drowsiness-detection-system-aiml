import bz2

file_path = "shape_predictor_68_face_landmarks.dat.bz2"
output_path = "shape_predictor_68_face_landmarks.dat"

with bz2.open(file_path, 'rb') as f_in:
    with open(output_path, 'wb') as f_out:
        f_out.write(f_in.read())

print("Extraction complete!")