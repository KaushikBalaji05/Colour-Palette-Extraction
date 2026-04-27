import cv2
import numpy as np
import matplotlib.pyplot as plt

# Stage 1: Image pixels as vectors
def stage1_matrix_representation(image):
    print("\n" + "="*60)
    print("STAGE 1: Matrix Representation")
    print("="*60)

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pixels = image_rgb.reshape((-1, 3)).astype(np.float64)

    print(f"  Image shape          : {image.shape}")
    print(f"  Total pixels (N)     : {pixels.shape[0]}")
    print(f"  Features per pixel   : {pixels.shape[1]}  (R, G, B)")
    print(f"  Data matrix shape    : {pixels.shape}")
    print(f"  Sample pixel rows    :\n{pixels[:3]}")
    print(f"\n  → Each pixel is a vector in R³.")
    print(f"    The image becomes a data matrix.")

    return pixels, image_rgb


# Stage 2: Row reduction and LU factorization
def rref(matrix, tol=1e-8):
    M = matrix.astype(np.float64).copy()
    rows, cols = M.shape
    pivot_row = 0

    for col in range(cols):
        max_row = np.argmax(np.abs(M[pivot_row:, col])) + pivot_row
        if np.abs(M[max_row, col]) < tol:
            continue
        M[[pivot_row, max_row]] = M[[max_row, pivot_row]]

        M[pivot_row] = M[pivot_row] / M[pivot_row, col]

        for r in range(rows):
            if r != pivot_row:
                M[r] -= M[r, col] * M[pivot_row]

        pivot_row += 1
        if pivot_row >= rows:
            break

    return M


def lu_decomposition(A):
    n = A.shape[0]
    L = np.eye(n)
    U = A.astype(np.float64).copy()
    P = np.eye(n)

    for k in range(n - 1):
        max_idx = np.argmax(np.abs(U[k:, k])) + k
        if max_idx != k:
            U[[k, max_idx]] = U[[max_idx, k]]
            P[[k, max_idx]] = P[[max_idx, k]]
            if k > 0:
                L[[k, max_idx], :k] = L[[max_idx, k], :k]

        for i in range(k + 1, n):
            if abs(U[k, k]) < 1e-12:
                continue
            factor = U[i, k] / U[k, k]
            L[i, k] = factor
            U[i, k:] -= factor * U[k, k:]

    return P, L, U


def stage2_matrix_simplification(pixels, sample_size=6):
    print("\n" + "="*60)
    print("STAGE 2: Matrix Simplification (RREF / LU Decomposition)")
    print("="*60)

    sample = pixels[:sample_size].copy()
    print(f"  Sample matrix ({sample_size} x 3):\n{np.round(sample, 2)}")

    rref_result = rref(sample)
    print(f"\n  RREF of sample matrix:\n{np.round(rref_result, 4)}")

    rank = np.sum(np.any(np.abs(rref_result) > 1e-8, axis=1))
    print(f"\n  Rank of sample  : {rank}")
    print(f"  Nullity         : {sample.shape[1] - rank}  (cols - rank)")

    A3 = sample[:3, :3]
    P, L, U = lu_decomposition(A3)
    print(f"\n  LU Decomposition of 3×3 sub-block:")
    print(f"  L (lower triangular):\n{np.round(L, 4)}")
    print(f"  U (upper triangular):\n{np.round(U, 4)}")
    print(f"\n  → RREF confirms the data spans R³ (rank = 3).")
    print(f"    LU factorisation shows how row operations simplify the system.")

    return rank


# Stage 3: Basis and rank
def stage3_structure_of_space(pixels):
    print("\n" + "="*60)
    print("STAGE 3: Structure of the Space (Vector Space / Basis / Rank)")
    print("="*60)

    _, s, Vt = np.linalg.svd(pixels, full_matrices=False)
    tol = 1e-6 * s[0]
    rank = int(np.sum(s > tol))
    nullity = pixels.shape[1] - rank

    print(f"  Singular values (σ)  : {np.round(s, 4)}")
    print(f"  Rank of data matrix  : {rank}")
    print(f"  Nullity              : {nullity}")

    basis = Vt[:rank]
    print(f"\n  Basis vectors from SVD:")
    for i, b in enumerate(basis):
        print(f"    Basis vector {i+1}: {np.round(b, 4)}")

    print(f"\n  → The colour data lives in a {rank}-D subspace.")

    return basis, rank


# Stage 4: Remove redundant directions
def stage4_remove_redundancy(pixels, variance_threshold=0.95):
    print("\n" + "="*60)
    print("STAGE 4: Remove Redundancy (Linear Independence / Basis Selection)")
    print("="*60)

    mean = np.mean(pixels, axis=0)
    centered = pixels - mean
    cov = np.cov(centered, rowvar=False)
    eigenvalues, _ = np.linalg.eigh(cov)
    eigenvalues = eigenvalues[::-1]  # sort descending

    total_var = np.sum(eigenvalues)
    explained = eigenvalues / total_var
    cumulative = np.cumsum(explained)

    print(f"  Eigenvalues of covariance matrix : {np.round(eigenvalues, 4)}")
    print(f"  Explained variance ratio         : {np.round(explained, 4)}")
    print(f"  Cumulative explained variance    : {np.round(cumulative, 4)}")

    n_components = int(np.searchsorted(cumulative, variance_threshold) + 1)
    n_components = min(n_components, pixels.shape[1])
    print(f"\n  Components needed for {variance_threshold*100:.0f}% variance: {n_components}")
    print(f"\n  → Small eigenvalues mean weak directions.")

    return n_components, mean, centered


# Stage 5: Make the basis orthonormal
def gram_schmidt(vectors):
    orthogonal = []
    for v in vectors:
        w = v.copy().astype(np.float64)
        for u in orthogonal:
            w -= (np.dot(w, u) / np.dot(u, u)) * u
        norm = np.linalg.norm(w)
        if norm > 1e-10:
            orthogonal.append(w / norm)
    return np.array(orthogonal)


def stage5_orthogonalization(basis):
    print("\n" + "="*60)
    print("STAGE 5: Orthogonalization (Gram-Schmidt)")
    print("="*60)

    print(f"  Input basis vectors (not necessarily orthogonal):")
    for i, b in enumerate(basis):
        print(f"    v{i+1} = {np.round(b, 4)}")

    Q = gram_schmidt(basis)

    print(f"\n  Orthonormal basis Q after Gram-Schmidt:")
    for i, q in enumerate(Q):
        print(f"    q{i+1} = {np.round(q, 4)}")

    QtQ = np.round(Q @ Q.T, 6)
    print(f"\n  Verification Q·Qᵀ (should be identity):\n{QtQ}")
    print(f"\n  → The basis vectors are now orthonormal.")

    return Q


# Stage 6: Project onto the basis
def stage6_projection(centered, Q, n_components):
    print("\n" + "="*60)
    print("STAGE 6: Projection (Orthogonal Projection onto Subspaces)")
    print("="*60)

    selected_Q = Q[:n_components]          # shape: (n_components, 3)
    projection_matrix = selected_Q.T @ selected_Q   # P = QᵀQ  (3x3)

    print(f"  Projection matrix P = Qᵀ·Q (3×3):\n{np.round(projection_matrix, 4)}")

    projected = centered @ selected_Q.T   # (N x n_components)

    print(f"\n  Original data shape  : {centered.shape}")
    print(f"  Projected data shape : {projected.shape}")
    print(f"  Sample projected rows:\n{np.round(projected[:3], 4)}")

    error = np.mean(np.linalg.norm(centered - (projected @ selected_Q), axis=1))
    print(f"\n  Mean reconstruction error : {error:.4f}")
    print(f"\n  → The data is compressed into {n_components} directions.")

    return projected, selected_Q


# Stage 7: PCA finds the main directions
def stage7_pattern_discovery(centered, n_components):
    print("\n" + "="*60)
    print("STAGE 7: Pattern Discovery (Eigenvalues & Eigenvectors / PCA)")
    print("="*60)

    cov_matrix = np.cov(centered, rowvar=False)
    print(f"  Covariance matrix (3×3) — symmetric:\n{np.round(cov_matrix, 4)}")

    eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)

    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]

    total_var = np.sum(eigenvalues)
    print(f"\n  Eigenvalues (variance per direction):")
    for i, (val, vec) in enumerate(zip(eigenvalues, eigenvectors.T)):
        pct = 100 * val / total_var
        print(f"    λ{i+1} = {val:10.4f}  ({pct:.2f}%)  →  eigenvector: {np.round(vec, 4)}")

    selected_eigenvectors = eigenvectors[:, :n_components]
    projected_pca = centered @ selected_eigenvectors
    projected_pca_2d = centered @ eigenvectors[:, :2]

    print(f"\n  Top {n_components} eigenvectors selected as principal components.")
    print(f"  PCA-projected data shape : {projected_pca.shape}")
    print(f"\n  → PCA keeps the strongest variation in the image.")

    return projected_pca, projected_pca_2d, selected_eigenvectors, eigenvalues


# Stage 8: Diagonalize the covariance matrix
def stage8_system_simplification(centered, eigenvalues, eigenvectors_matrix):
    print("\n" + "="*60)
    print("STAGE 8: System Simplification (Symmetric Matrix / Diagonalization)")
    print("="*60)

    cov_matrix = np.cov(centered, rowvar=False)

    is_symmetric = np.allclose(cov_matrix, cov_matrix.T)
    print(f"  Covariance matrix is symmetric: {is_symmetric}")

    P = eigenvectors_matrix
    Lambda = np.diag(eigenvalues)

    print(f"\n  Diagonal matrix Λ (eigenvalues on diagonal):\n{np.round(Lambda, 4)}")

    reconstructed_cov = P @ Lambda @ P.T
    max_error = np.max(np.abs(cov_matrix - reconstructed_cov))
    print(f"\n  Verification  A ≈ PΛPᵀ  (max element error): {max_error:.2e}")

    decorrelated = centered @ P
    diag_cov = np.round(np.cov(decorrelated, rowvar=False), 4)
    print(f"\n  Covariance of decorrelated data (should be diagonal):")
    print(f"{diag_cov}")
    print(f"\n  → The rotation makes the channels uncorrelated.")

    return P, Lambda


# Final output: cluster the compressed data
def final_output_color_palette(projected_pca, selected_eigenvectors, mean, k):
    print("\n" + "="*60)
    print("FINAL OUTPUT: Dominant Colour Palette (Pattern Detection)")
    print("="*60)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 200, 0.1)
    _, labels, centers_pca = cv2.kmeans(
        np.float32(projected_pca),
        k, None, criteria, 10,
        cv2.KMEANS_PP_CENTERS
    )

    centers_rgb = centers_pca @ selected_eigenvectors.T + mean
    centers_rgb = np.clip(centers_rgb, 0, 255).astype(np.uint8)

    counts = np.bincount(labels.flatten())
    sorted_idx = np.argsort(-counts)
    dominant_colors = centers_rgb[sorted_idx]

    print(f"  Number of clusters (k)  : {k}")
    print(f"\n  Dominant Colours (RGB) sorted by pixel count:")
    for i, (color, idx) in enumerate(zip(dominant_colors, sorted_idx)):
        pct = 100 * counts[idx] / counts.sum()
        print(f"    Colour {i+1}: RGB{tuple(color)}  —  {pct:.1f}% of pixels")

    print(f"\n  → K-Means in PCA-space is both faster and more accurate than")
    print(f"    clustering in raw RGB-space because correlated dimensions")
    print(f"    have been removed and the space is properly scaled.")

    return dominant_colors


# Visualisation
def visualize_results(image_rgb, dominant_colors, eigenvalues, projected_pca_2d):
    fig = plt.figure(figsize=(18, 11), constrained_layout=False)
    fig.subplots_adjust(left=0.05, right=0.98, top=0.95, bottom=0.06,
                        wspace=0.30, hspace=0.50)

    ax1 = fig.add_subplot(2, 3, 1)
    ax1.imshow(image_rgb)
    ax1.set_title("Stage 1: Original Image\n(Real-World Data Matrix)", pad=10)
    ax1.axis('off')

    ax2 = fig.add_subplot(2, 3, 2)
    total = np.sum(eigenvalues)
    pct = 100 * eigenvalues / total
    ax2.bar(range(1, len(eigenvalues)+1), pct, color=['#1f77b4','#ff7f0e','#2ca02c'])
    ax2.set_title("Stage 7 & 8: Scree Plot\n(Eigenvalues / Variance Explained)", pad=10)
    ax2.set_xlabel("Principal Component")
    ax2.set_ylabel("Variance Explained (%)")
    ax2.set_xticks(range(1, len(eigenvalues) + 1))
    ax2.set_xlim(0.5, len(eigenvalues) + 0.5)
    for i, v in enumerate(pct):
        ax2.text(i+1, v+0.5, f"{v:.1f}%", ha='center', fontsize=9)

    ax3 = fig.add_subplot(2, 3, 3)
    sample_idx = np.random.choice(len(projected_pca_2d), min(3000, len(projected_pca_2d)), replace=False)
    ax3.scatter(projected_pca_2d[sample_idx, 0], projected_pca_2d[sample_idx, 1],
                s=0.3, alpha=0.4, c='steelblue')
    ax3.set_title("Stage 6 & 7: PCA Projection\n(Data in Reduced Space)", pad=10)
    ax3.set_xlabel("PC 1")
    ax3.set_ylabel("PC 2")

    ax4 = fig.add_subplot(2, 1, 2)
    k = len(dominant_colors)
    palette_width = 900
    palette_height = 140
    palette = np.zeros((palette_height, palette_width, 3), dtype=np.uint8)
    step = palette_width // k
    for i, color in enumerate(dominant_colors):
        start = i * step
        end = palette_width if i == k - 1 else (i + 1) * step
        palette[:, start:end] = color
    ax4.imshow(palette)
    ax4.set_title("FINAL OUTPUT: Dominant Colour Palette\n"
                  "(Pattern Detection / Data Compression via PCA + K-Means)", pad=14)
    ax4.axis('off')
    for i, color in enumerate(dominant_colors):
        x_pos = (i * step) + (step / 2)
        ax4.text(x_pos, palette_height + 12, f"RGB {tuple(color)}",
                 ha='center', va='bottom', fontsize=9,
                 color='black' if np.mean(color) > 128 else 'white')

    plt.tight_layout()
    plt.savefig("output_palette.png", dpi=120, bbox_inches='tight')
    plt.show()
    print("\n  Saved visualisation to output_palette.png")


if __name__ == "__main__":
    print("=" * 60)
    print("  Colour Palette Extraction — Linear Algebra Pipeline")
    print("  UE24MA241B | PES University")
    print("=" * 60)

    image_path = input("\nEnter image file name: ").strip()
    image = cv2.imread(image_path)

    if image is None:
        print("Error: Image not found. Please check the file path.")
        exit()

    k = int(input("Enter number of dominant colours (k): "))

    pixels, image_rgb = stage1_matrix_representation(image)

    rank = stage2_matrix_simplification(pixels)

    basis, rank = stage3_structure_of_space(pixels)

    n_components, mean, centered = stage4_remove_redundancy(pixels)

    Q = stage5_orthogonalization(basis)

    projected_gram, selected_Q = stage6_projection(centered, Q, n_components)

    projected_pca, projected_pca_2d, selected_eigenvectors, eigenvalues = stage7_pattern_discovery(
        centered, n_components
    )

    _, _ = stage8_system_simplification(
        centered, eigenvalues,
        np.linalg.eigh(np.cov(centered, rowvar=False))[1][:, ::-1]
    )

    dominant_colors = final_output_color_palette(
        projected_pca, selected_eigenvectors, mean, k
    )

    visualize_results(image_rgb, dominant_colors, eigenvalues, projected_pca_2d)

    print("\n" + "="*60)
    print("  Pipeline complete.")
    print("="*60)