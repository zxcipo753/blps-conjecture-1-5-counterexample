# The product of membrane and buckling eigenvalues at the same index

**Peiwei Wu and Qian Peng** · December 25, 2026  
Correspondence to [Qian Peng](mailto:qianpeng@student.unimelb.edu.au)

[Article](main.pdf) · [LaTeX source](main.tex) · [Verification program](verify.py)

## Results

Write $\lambda_j,\sigma_j,\Lambda_j$ for the Dirichlet membrane, buckling and vibrating clamped plate eigenvalues. Indices start at one and count multiplicity. [Buoso, Luzzini, Provenzano and Stubbe, Conjecture 1.5](https://arxiv.org/pdf/2104.11686#page=3) ask whether $\Lambda_j>\lambda_j\sigma_j$ holds at every index.

- **Same index.** In every dimension $d\ge2$, for each positive integer $p$, one smooth bounded domain with closure diffeomorphic to a closed ball satisfies $\Lambda_{2p}<\lambda_{p+1}\sigma_{p+1}$. The inequality reverses throughout $p<j\le2p$. The positive sign is universal only at the first index. At each prescribed $j\ge2$ all three signs occur.
- **Different indices.** The least plate index giving a universal strict lower bound by $\lambda_i\sigma_k$ is $i+k-1$. For every $d\ge2$ and $i,k\ge1$ with $i+k\ge3$, a smooth domain of the same topological type realizes $\Lambda_{i+k-2}<\lambda_i\sigma_k$. In the plane, a rectangle with two cuts is paired with a smaller rectangle for $i>k$. A rectangle with four cuts is paired with a disk for $k>i$.
- **Strict convexity in the plane.** At every prescribed $j\ge5$, each sign occurs on a smooth strictly convex planar domain. For each $l\ge57$ there is a single such domain with reversals at every integer in $[6.94l,7.02l-3.53]$. The least index permitting reversal in this class lies between 2 and 5 inclusive. The cases $j=2,3,4$ remain open here.

**Fixed domains.** Theorem 1.4 proves eventual positivity on a fixed smooth domain using two-term spectral asymptotics. The general smooth-domain statement uses [Wu and Peng, Theorem 1.1](https://doi.org/10.5281/zenodo.25283919) and [Peng and Wu, Theorem A](https://doi.org/10.5281/zenodo.25514663). Section 8 states the dynamical hypothesis under which the first preprint suffices together with the scalar and plate laws. Theorems 1.1–1.3 are independent of both preprints.

## Reproducing the finite checks

Run from this directory with Python 3.8 or later and assertions enabled. The standard library suffices. The program takes no input files and makes no network requests.

~~~sh
python3 verify.py
~~~

The final line on success is **All finite checks passed.** The default run uses integers and rational numbers, including rigorous enclosures of $\pi$. Decimal output is rounded only for display.

| Part of the article | Scope of the checks |
| --- | --- |
| §§3.1–3.2 | Constraint matrix signs for the two cuts, clamped edge conditions and the signs of all 157 leading minors in each plate parity. Determinant residues are additional checks. |
| §3.3 | Both planar choices of thresholds. For the four cuts the program checks the four lists of negative pivots with explicit tail and rounding allowances. Two integer vectors found by elimination are tested in the original rational forms of order 1061. A separate reconstruction checks boundary traces and integrates the squared Laplacian cell by cell. |
| §4.1 | Rectangle counts for 7 and for every integer from 9 through 210. Upper Schur complements provide lower bounds on negative indices, sufficient for the two counting inequalities. |
| §4.2 | Enclosing rectangle counts, interval tests with flux and harmonic corrections, and the exact plate pivot lists for 5, 6 and 8. |
| §4.3 | The 134 subinterval estimates, final mode bounds, transverse minors, beam cutoff constants, 96 rational lengths for 211 through 306 and the arithmetic at the start of the infinite range. The beam comparison and the argument for every $j\ge307$ are analytic. |
| §§5–6 | Bessel series bounds, trial integrals and tail estimates for the components. Finite checks through dimension 200 include radial corrector identities and the arithmetic of the ball estimates. |
| §8 | A finite recurrence check. The sign in every dimension follows from the integral comparison in the paper. |

The program uses the analytic bounds on omitted modes derived in the article. Domain approximation, joining, capacity limits, general-dimensional estimates and spectral asymptotics require the proofs in the article. The optional command below adds a floating-point quadrature diagnostic for the two boundary integrals in nine dimensions. It plays no role in certifying the inequalities.

~~~sh
python3 verify.py --quadrature
~~~

## Building the article

The source includes the figures and bibliography. The supplied PDF was built with Tectonic 0.17.0.

~~~sh
tectonic main.tex
~~~

## License

[Creative Commons Attribution 4.0 International](LICENSE).

