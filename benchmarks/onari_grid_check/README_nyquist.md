# A dynamic check on the Onari benchmark

These are the V = 1.2 inputs to the [frequency-cutoff study](README_cutoff.md). That page includes the reproduction commands.

## Does a pole appear at nonzero transfer?

All 54 states pass the sampled reduced FLEX denominator check. Across 124,395,520 pairs of momentum and bosonic frequency, the smallest spin denominator is 0.189221 and the smallest charge denominator is 0.217800. These use $1-U\chi_0$ and $D=1+[U+4V(\cos q_x+\cos q_y)]\chi_0$ respectively. The five-bond static pairing calculation has different ladders. [Every reconstructed bubble](cutoff_dynamic.csv) agrees with H-wave's time-domain kernel on the same symmetrized input to within 2.33 × 10⁻¹² absolute.

[cutoff_dynamic.py](cutoff_dynamic.py) computes a cyclic correlation without complex conjugation. Write $r_n=\beta\omega_n$ and let $c$ be the FLEX tail coefficient. Removing $c/(i\omega_n)$ and restoring $-\beta c/2$ away from zero imaginary time gives an effective spectrum

$$\widetilde G(k,n)=G(k,n)+i\beta c\left[\frac{1}{r_n}-\frac{1}{2M}\cot\left(\frac{r_n}{2M}\right)\right].$$

This follows from $\sum_{j=1}^{M-1}\exp(i r_n j/M)=i\cot(r_n/(2M))$. At time zero, the product of the two one-sided values equals the squared midpoint minus $(\beta c/2)^2$. Including this endpoint term gives

$$\chi_0(q,m)=-\frac{T}{L^2}\sum_{k,n}\widetilde G(k,n)\widetilde G(k+q,n+m)+\frac{\beta c^2}{4M},$$

where the indices wrap on the grid.

### Nyquist control

At $q=0$, $m=M/2$, take a single pole $G=1/(i\omega_n)$. For $c=0$ the two halves of the grid give equal products. Partial fractions in $p$ and $M-p$ for odd $1\le p<M$ give

$$\chi_0=-\frac{2}{\pi^2 T}\sum_{p\ {\rm odd}}\frac{1}{p(M-p)}=-\frac{4}{\pi^2 TM}\left(H_M-\tfrac12 H_{M/2}\right),$$

where $H_j$ is the harmonic number. For $c=1$, $\cot(x\pm\pi/2)=-\tan x$ makes every product $\beta^2/(4M^2)$, exactly cancelled by the endpoint term. [The control](cutoff_nyquist.py) checks the first formula and verifies that the unit-tail pole yields $\beta/4$ at zero transfer and zero at every other frequency.

For the pure pole with $c=0$, the slope of $M(1-D)$ against $\ln M$ approaches $2(U+8V)/(\pi^2 T)=137.797$. On the [dressed 20 × 20 grid](cutoff_nyquist.csv), successive doubling slopes run from 145.983 to 137.937. With $c=1$, $M^2(D-1)$ changes from 15,890 to 17,235. These comparisons concern one moving frequency and do not determine how fast the pairing eigenvalue converges.

## Conditional error rates at the Nyquist frequency

The pure pole explains a leading term even for some dressed inputs. For positive odd $p<M$ let $G_p(k)=a_p(k)+i[-1/(\pi T p)+d_p(k)]$, with real $a_p,d_p$ and conjugate negative-frequency values. Denote the momentum average by angle brackets. Suppose that at fixed $T$, $|a_p|\le A/p^2$ and $|d_p|\le B/p^3$ uniformly in grid size and momentum. These are assumptions on a family of states. Passing a finite number of checks cannot prove them for arbitrary $M$.

Set $s=M-p$. At $q=0$, $m=M/2$ the bubble pairs $G_p$ with $G_s^*$. The part quadratic in the remainders is

$$R=-2T\sum_{p\ {\rm odd},\,0<p<M}\langle a_p a_s+d_p d_s\rangle.$$

For either choice of $c$, $R=O(M^{-2})$ by splitting the sum at $M/2$ and bounding the factor with the larger index. Expanding the two products in the cyclic formula gives the exact identities

$$\chi_0^{(0)}=\chi_{\rm pole}^{(0)}+R+\frac{4}{\pi}\sum_p\frac{\langle d_p\rangle}{s},\qquad
\chi_0^{(1)}=R+\frac{2}{M}\sum_p\tan\left(\frac{\pi p}{2M}\right)\langle d_p\rangle.$$

Each formula uses the residuals of its own input. For $p\le M/2$, $1/s\le 2/M$ and the tangent is $O(p/M)$. For $p>M/2$, $d_p=O(M^{-3})$ and the tangent is $O(M/s)$. The two mixed terms are therefore $O(M^{-1})$ and $O(M^{-2})$, respectively. It follows that

$$\chi_0^{(0)}=-\frac{2\ln M}{\pi^2TM}+O(M^{-1}),\qquad
\chi_0^{(1)}=O(M^{-2}).$$

If each fixed-$p$ momentum average $\langle d_p\rangle$ also converges as $M$ grows, the leading $O(M^{-1})$ remainder in the first formula has a limiting coefficient. Indeed, after multiplying the mixed term by $M$, the $p>M/2$ part is $O(M^{-2}\ln M)$ and the rest is dominated by $2B/p^3$ up to a constant prefactor. This additional condition suffices for the doubling slope of $M(1-D)$ versus $\ln M$ to approach the pure-pole value. Neither rate is a statement about the low-frequency part of the solution or the static pairing eigenvalue.

The columns `pole`, `mixed` and `quadratic` in [the dynamic table](cutoff_dynamic.csv) give the three terms of each identity. The largest absolute reconstruction error across the 54 input states is below 3 × 10⁻¹⁷. The last two columns report the observed maxima of $p^2|a_p|$ and $p^3|d_p|$. These finite-grid checks cannot establish uniform bounds as $M$ grows.
