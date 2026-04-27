# Colour Palette Extraction Using Linear Algebra

This project extracts dominant colours from an image using a full linear algebra pipeline.

Instead of directly clustering raw RGB values, it first analyzes image data as vectors, reduces redundancy, finds principal directions with PCA, and then performs K-Means clustering in the reduced space.

---

## 📌 Key Highlights

* Applies **linear algebra concepts** (SVD, PCA, Gram-Schmidt, LU decomposition) on real image data
* Reduces dimensionality before clustering for improved efficiency
* Demonstrates theoretical concepts through a **complete working pipeline**
* Produces visual insights such as scree plots, PCA projections, and dominant colour palettes

---

## 🖼️ Sample Output

The following output shows:

* Original image
* Scree plot (variance explained)
* PCA projection
* Dominant colour palette

![Output](assets/output_palette.png)

---

## 📂 Project Structure

```bash
LA-Mini-Project/
│
├── main.py
├── README.md
├── requirements.txt
├── .gitignore
│
├── data/
│   └── sample_images/
│       ├── Rickroll.png
│       ├── VanGoghImage.jpg
│
├── assets/
│   └── output_palette.png
```

---

## 🧠 Concepts Covered

* Matrix representation of image pixels
* RREF and LU decomposition
* Rank, nullity, and basis
* Linear independence and basis selection
* Gram-Schmidt orthogonalization
* Orthogonal projection
* Eigenvalues, eigenvectors, and PCA
* Symmetric matrix diagonalization
* K-Means clustering for pattern detection

---

## ⚙️ Requirements

```bash
pip install opencv-python numpy matplotlib
```

---

## ▶️ How To Run

```bash
python main.py
```

Then provide:

* Image path (example: `data/sample_images/Rickroll.png`)
* Number of dominant colours `k` (example: `5`)

---

## 💡 Observations

* PCA reduces correlated RGB channels into fewer independent components
* Most variance is captured in the top principal components
* Clustering in PCA space is more stable and efficient than raw RGB space

---

## 📝 Notes

* Ensure the image path is correct
* Large images may increase runtime
* Typical `k` values between 3–8 give good results
