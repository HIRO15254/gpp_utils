# Search-space smoothing survey for GPP with SA/EO: findings

## 0. Read this first: what is and is not verified

Both web budgets ran out partway through (they are shared across agents): WebSearch after about 25 queries, WebFetch after about 50 pages. Consequences:

- Category 1 (smoothing lineage) and Category 3 (elementary landscapes) are mostly confirmed from pages I opened.
- Category 2 (threshold accepting, basin hopping, diffusion equation method, Gaussian continuation, deterministic/mean-field annealing, guided local search, local entropy and others) could not be looked up. Those entries are from memory, marked [unverified], and carry no URL. A follow-up search pass is needed before they go into a bibliography.

Status tags:
- **[V]**: bibliographic data and described content read on a page this session.
- **[V-title]**: title/venue seen in search results or a citing paper; content from memory.
- **[unverified]**: recalled only.

URLs are only ones that appeared in this session. No files were written. I read `/home/user/gpp_utils/docs/algorithms.md` (read-only) to match the project's cost function and smoothing variants, and ran small inline Python checks.

## 1. Headline answer to the theory question

**The claim is confirmed, with one sign caveat and one correction to the framing.**

**Wave equation.** For an elementary landscape, the neighbourhood average is `Avg_{y in N(x)} f(y) = f(x) + (k/d)(fbar - f(x))`. Here `d` is the neighbourhood size and `k` a landscape constant. Source: Whitley, Sutton and Howe 2008 [V], restating Grover 1992. Stadler 1996 [V abstract] gives the equivalent definition: f is, up to an additive constant, an eigenfunction of the graph Laplacian of the move graph.

**Consequence (two-line derivation, mine).** `g = (1-a) f + a Avg_N f = (1 - a k/d) f + (a k/d) fbar`.
- If `1 - a k/d > 0`, g is a strictly increasing affine function of f. Every comparison between states is preserved, so local minima, plateaus and basins are identical.
- Metropolis at temperature T on g is the same Markov chain as on f at `T/(1 - a k/d)`.
- Sign caveat: if `k/d > 1` the order reverses. This only happens at tiny n.

**GPP constants (my derivation, checked numerically on an n=10 graph to 1e-15).**

| Neighbourhood | Cost | k | d | fbar |
|---|---|---|---|---|
| Swap | cut | 2(n-1) | n²/4 | n·m / (2(n-1)) |
| Flip | cut + alpha·(n₊ - n₋)² (the project's cost) | 4 | n | m/2 + alpha·n |

Whitley et al. 2008 and 2014 [V] list min-cut partition / min bisection under swap as elementary. They give k and d explicitly only for TSP 2-opt (k = n-1, d = n(n-3)/2).

**Correction to the framing.** Cut plus a *quadratic* imbalance penalty under single flips is not a sum of two elementary landscapes. Both terms are Walsh order 2, so the sum is a single elementary landscape. It becomes a superposition (order 1 plus order 2) only with a linear term: a non-zero target imbalance, unequal vertex weights, or an |imbalance| penalty. I checked numerically that those variants are not affine.

**Multi-step averaging.** All of these are again affine on an elementary landscape:
- t-step random walk: `P^t f = fbar + (1 - k/d)^t (f - fbar)`.
- Heat kernel and the noise operator T_rho: for order 2, `T_rho f = fbar + rho² (f - fbar)`.
- Sphere averages at any radius. I checked the distance-2 spheres for both Flip and Swap.

**Sums of elementary landscapes.** Here averaging is a genuine low-pass filter. Chicano, Sutton, Whitley and Alba [V] give `E[f(M_p(x))] = sum_j (1-2p)^j f_[j](x)`, which is exactly T_rho with rho = 1-2p. Higher-order components shrink faster, so relative weights change and minima can appear or vanish. Known decompositions:
- MAX-k-SAT: exactly k components (Sutton, Howe and Whitley 2009 [V]).
- QAP: 3 components; subset sum: 2 (Chicano, Whitley and Alba 2011 [V]).
- GPP: a single spectral line, so there is nothing to filter.

**What this means for the student's four variants (my inference):**

- **(c) W-Avg** (`weighted_average`, `all_average`, including the distance-2 extension) is exactly a temperature rescale. The shift in Θ = log10 T is below the baseline grid step of 0.05:

| n | Flip slope 1 - 4/n | Flip ΔΘ | Swap slope 1 - 8(n-1)/n² | Swap ΔΘ |
|---|---|---|---|---|
| 124 | 0.968 | 0.014 | 0.936 | 0.029 |
| 250 | 0.984 | 0.007 | 0.968 | 0.014 |
| 500 | 0.992 | 0.0035 | 0.984 | 0.007 |

  The exact distance-2 average at n=124 has slope 0.936 (Flip) and 0.874 (Swap). "No clear gain" is therefore a theorem here, and it makes a good pipeline control.

- **(b) K-rand** is not an unbiased version of (c). The project's SA holds the accepted estimate until the next decision, which makes it a pseudo-marginal Metropolis chain. Its stationary law is `pi(x) ∝ E_S[exp(-Ê_S(x)/T)]`. That is exact SA on an effective energy `F(x) = -T log E_S exp(-Ê_S/T) ≈ a f(x) + b - Var(Ê)/(2T)`.
  - For K=1 this is the radius-1 local free energy `-T log mean_{y in N(x)} exp(-f(y)/T)`, a local-entropy-type landscape whose smoothing strength is tied to 1/T.
  - I confirmed this by simulation on a 6-vertex graph: total-variation distance 0.006 to this prediction, against 0.13 and 0.10 to the Boltzmann law of the exact-average landscape.
  - Pseudo-marginal chains are known to stick when the estimate variance is large relative to T. That is a testable explanation for the poor results.

- **(a) Gu–Huang on a 0/1 adjacency** is affine in the cut under Swap, and additionally changes only the balance coefficient under Flip. The project docs already state this (`docs/algorithms.md`, line 84).

- **(d) Continuous relaxation** is the only variant that changes the representation. That is consistent with it being the only one showing any gain.

**To change GPP's local-minimum structure, a smoothing must break one of three things:** linearity in f, uniformity over the move graph, or the instance/representation itself. The ideas in section 7 are organised around this.

## 2. Category 1: the search-space smoothing lineage

1. **Gu and Huang 1994**, "Efficient local search with search space smoothing: a case study of the traveling salesman problem (TSP)", IEEE Trans. SMC 24(5):728–735. [V] https://manuscript.isc.ac/Inventory/49/1104934.htm
   - Mechanism: instance-level. Distances are normalised and pushed toward the mean by a power transform with factor α ≥ 1 (α → ∞ gives a flat landscape). A sequence of instances is solved from smoothest to original, each warm-starting the next, with ordinary local search.
   - Result: "significantly improves" local search on random TSPs (abstract; no figures on the page I saw).
   - Transfer to GPP: vacuous for SA on unweighted graphs (see section 1). Not vacuous for EO: with non-edges given weight b > 0, the good-edge-fraction fitness drifts toward a gain-based ranking. That is a one-parameter fitness family (my inference).

2. **Schneider, Dankesreiter, Fettes, Morgenstern, Schmid and Singer 1997**, "Search-space smoothing for combinatorial optimization problems", Physica A 243:77–112. [V abstract] https://econpapers.repec.org/RePEc:eee:phsmap:v:243:y:1997:i:1:p:77-112
   - Mechanism: frames three routes past barriers: richer moves, a temperature-like walker, or removing the barriers by smoothing. Per the related-work section of Shi et al. [V], it introduces exponential, hyperbolic, sigmoidal and logarithmic smoothing functions.
   - Transfer: same degeneracy on 0/1 graphs. The three-route framing is a useful organising device for the thesis.

3. **Coy, Golden, Runger and Wasil 1998**, "See the forest before the trees: fine-tuned learning and its application to the traveling salesman problem", IEEE Trans. SMC-A 28(4):454–464. [V] https://manuscript.isc.ac/Inventory/49/1395878.htm
   - Mechanism: "data approximation followed by sequential data refinement", with a large TSP experiment on how and why it works.
   - From memory, not confirmed: their explanation is that local search on the smoothed instance makes moves that are uphill in the true cost, so smoothing acts like an implicit acceptance rule.
   - Transfer: if that reading holds, smoothing is largely redundant with constant-T SA.

4. **Coy, Golden and Wasil 2000**, "A computational study of smoothing heuristics for the traveling salesman problem", EJOR 124(1):15–27. [V abstract] https://iaorifors.com/paper/32028
   - Mechanism and result: eight smoothing heuristics against 2-opt and 3-opt on 40 random Euclidean and 30 library instances. Per Shi et al. [V], they also proposed sequential smoothing that alternates convex and concave functions. Baselines are greedy local search only.
   - Transfer: an oscillating rather than monotone smoothing level is an option, but only for weighted instances.

5. **Coy, Golden, Runger and Wasil 2001**, "Using experimental design to find effective parameter settings for heuristics", J. Heuristics 7:77–97. [V] https://www.cs.ubc.ca/~hutter/EARG.shtml/earg/stack/fulltext.pdf
   - Result: Lagrangean-relaxed sequential smoothing on vehicle routing averages 2.27% above best-known over 34 problems, against 2.44% for tabu search and 3.04% for record-to-record travel. Random parameter vectors were always worse than tuned ones.
   - Transfer: a non-TSP application; shows schedule sensitivity.

6. **Liang, Yao and Newton 1999**, "Combining landscape approximation and local search in global optimization", CEC'99, pp. 1514–1520. [V-title] https://dblp.org/rec/conf/cec/Liang0N99
   - Mechanism (from memory): fit a smooth approximation of the landscape from sampled points, then run local search. Continuous optimisation.
   - Transfer: weak. A surrogate fitted from samples plays the same role as averaging.

7. **Dong, Hong, Qi, Wang, Chen and Gu 2003**, "VLSI module placement with pre-placed modules and considering congestion using solution space smoothing", ASP-DAC 2003. [V] https://cecs.uci.edu/~papers/compendium94-03/papers/2003/aspdac03/pdffiles/08b_4.pdf
   - Mechanism: block sizes are made near-uniform at large α and restored as α → 1, over a BSG-based local search.
   - Result: for example ami33 at 92.47% area usage, ami49 at 94.76%.
   - Transfer: instance smoothing needs a real-valued instance attribute. Unweighted GPP has none, so it needs derived weights (idea 4).

8. **Dong et al. 2003**, "Solution space smoothing with five smoothing function for VLSI module placement", ASICON'03, pp. 132–135. [citation seen in item 9 only]

9. **Dong, Guo, Yuan, Wang and Hong (c. 2005–06; venue not on the PDF)**, "Stochastic local search using the search space smoothing meta-heuristic: a case study". [V] https://www.atlantis-press.com/article/213.pdf
   - Mechanism: replaces the greedy acceptance of smoothing with a probabilistic rule in which the smoothing factor α takes the place of temperature.
   - Result (percent excess over optimum, TSPLIB): greedy version 5.9–15.2, stochastic version 0.7–1.6, at 20–30 times the run time.
   - Transfer: the gain comes from stochastic acceptance. Once added, the smoothing level is a temperature.

10. **Hasegawa and Hiramatsu 2013**, "Mutually beneficial relationship in optimization between search-space smoothing and stochastic search", Physica A 392(19):4491–4501. [V abstract] https://econpapers.repec.org/RePEc:eee:phsmap:v:392:y:2013:i:19:p:4491-4501
    - Mechanism: constant-temperature Metropolis as the local search inside Gu–Huang smoothing, on two random TSP classes.
    - Result: Metropolis relaxation stays effective on smoothed landscapes, and the hybrid is effective over a wider temperature range than Metropolis alone.
    - Transfer: the closest precedent to the thesis setup. The reported gain is robustness in T, and it relies on real-valued distances.

11. **Hasegawa and Hiramatsu 2012**, "Functional characteristics of the search-space smoothing method in combination with the Metropolis algorithm I / II", Proc. JSME Optimization Symposium. [V] https://www.jstage.jst.go.jp/article/jsmeopt/2012.10/0/2012.10__2208-1_/_article/-char/en and https://www.jstage.jst.go.jp/article/jsmeopt/2012.10/0/2012.10__2209-1_/_article/-char/en
    - Result (part II): an effective intermediate smoothing factor exists, interbasin relaxation peaks near it, and the hybrid's "functional characteristics closely resemble those of SA".
    - Transfer: supports testing a fixed level. Expect an optimum level that acts like an optimum temperature.

12. **Hasegawa and Kim 2014**, "Simulated annealing in the variable landscape", JPS Conf. Proc. 1, 019009; **Hasegawa 2015**, "Functionality limit of classical simulated annealing", J. Phys. Conf. Ser. [V-title, from the grant page] https://kaken.nii.ac.jp/en/grant/KAKENHI-PROJECT-24656071
    - Content not read. Transfer: check for fixed-level results.

13. **Shi, Sun, Zhang and Ye 2019/2022**, "Homotopic convex transformation: a new landscape smoothing method for the traveling salesman problem", arXiv:1906.03223; IEEE Trans. Cybern. 52(1):495–507 per a citing paper. [V] https://arxiv.org/abs/1906.03223v3 and https://ar5iv.labs.arxiv.org/html/1906.03223
    - Mechanism: `g = (1-λ) f_o + λ f_c`. The second term is a unimodal "convex-hull TSP" built by placing cities on a circle in the order of a known local optimum. An iterative version refreshes that optimum.
    - Result: fewer local optima and higher fitness-distance correlation as λ rises on Euclidean instances, mixed on non-Euclidean ones (for brazil58, local-optimum density rises for 0.01 ≤ λ ≤ 0.08). Beats 3-Opt, Lin–Kernighan and two older smoothing heuristics up to 20,000 cities.
    - Transfer: direct. Mix the cut with a unimodal function centred on an elite partition (idea 3). The added term is order 1, so it genuinely changes minima.

14. **Wang, Shi, Sun, Liefooghe and Zhang 2024**, "A new parallel cooperative landscape smoothing algorithm and its applications on TSP and UBQP", arXiv:2401.03237. [V] https://arxiv.org/abs/2401.03237v2
    - Mechanism: extends the above to unconstrained binary quadratic programming with a provably unimodal toy problem, an iterated-local-search wrapper, and a parallel cooperative version.
    - Transfer: this is the closest problem to GPP (GPP with a quadratic penalty is a binary quadratic problem). The toy construction ports almost verbatim.

15. **Wang, Shi, Sun, Liefooghe, Zhang and Fan 2024**, "On the effects of smoothing rugged landscape by different toy problems: a case study on UBQP", arXiv:2407.19676. [V] https://arxiv.org/html/2407.19676v1
    - Result (10 instances, n=2500): one toy matrix beats plain iterated local search on 10/10, another on 8/10, and a random-magnitude one is worse on 9/10. Quote: "We can not simply assume that the flatter the landscape, the better the smoothing effect."
    - Transfer: the choice of toy landscape matters as much as λ.

16. **Leleu, Reifenstein, Yamamura and Ganguli 2026**, "Reshaping global loop structure to accelerate local optimization by smoothing rugged landscapes", arXiv:2602.01490. [V] https://www.alphaxiv.org/abs/2602.01490
    - Mechanism: M copies of the instance graph with inter-layer edges rewired by a mixing kernel; the local update rule is unchanged.
    - Result: on degree-3 random regular Ising graphs (N=90, greedy search), 8 layers need 2.57M operations against 9.49M. The effect is non-monotonic in mixing strength. The independent-set comparison is not compute-matched.
    - Transfer: GPP is an Ising problem with a magnetisation constraint, and only the instance changes (idea 13).

17. **Zhang and Looks 2005**, "A novel local search algorithm for the traveling salesman problem that exploits backbones", IJCAI. [V-title] https://ijcai.org/proceedings/2005/182
    - Mechanism (from memory): edge frequencies across local optima bias later searches.
    - Transfer: an estimated co-membership matrix could reweight the instance.

18. **Min, Bai and Gomes 2023**, "Unsupervised learning for solving the travelling salesman problem", NeurIPS 2023. [V] https://arxiv.org/abs/2303.10538v2
    - Clarification: this does not claim landscape smoothing. "Smoothing" there means graph-network oversmoothing, which they avoid. The claim is search-space reduction: 4950 edges to about 583 on TSP-100.
    - Transfer: none as smoothing; it is neighbourhood pruning. A follow-up title on size and hardness generalisation exists (arXiv:2403.20212, title only).

19. **Xia, Yang, Liu, Liu, Song and Bian 2024**, "Position: rethinking post-hoc search-based neural approaches for solving large-scale traveling salesman problems", arXiv:2406.03503. [V] https://arxiv.org/html/2406.03503v1
    - Result: a temperature-softmax of the distance matrix matches most learned heat maps (gaps 1.44% / 2.20% / 3.13% at 500 / 1000 / 10000 cities).
    - Transfer: check learned guidance against trivial baselines.

20. **Pan, Wang, Ying, Xue and Yu 2024–26**, "Beyond the heatmap: a rigorous evaluation of component impact in MCTS-based TSP solvers", arXiv:2411.09238. [V] https://www.arxiv.org/pdf/2411.09238
    - Result: a zero heat map with tuned search reaches 0.66% on TSP-500; a parameter-free nearest-neighbour prior matches learned maps.
    - Transfer: methodological. Tune the baseline before crediting a landscape modification.

21. **Li, Guo, Wang and Yan 2023**, "T2T: from distribution learning in training to gradient search in testing for combinatorial optimization", NeurIPS 2023 [V] https://proceedings.nips.cc/paper_files/paper/2023/file/9c93b3cd3bc60c0fe7b0c2d74a2da966-Paper-Conference.pdf; and **Yu et al. 2024**, "DISCO", arXiv:2406.19705 [V] https://arxiv.org/html/2406.19705v3
    - Neither frames itself as landscape smoothing. Noise-then-denoise is a learned perturbation.
    - Transfer: low.

22. **Feng and Yang 2025**, "Regularized Langevin dynamics for combinatorial optimization", ICML 2025. [V] https://arxiv.org/html/2502.00277v3
    - Mechanism: fixes the expected Hamming distance per update, with SA and neural versions.
    - Result: beats a prior sampling-based SA baseline on independent set, clique and max-cut, at roughly 5–20% of its run time on independent set.
    - Transfer: max-cut is the same order-2 landscape as GPP-Flip. Move size, not objective smoothing, is the lever.

## 3. Category 2: related cost-function transformations

Confirmed this session:

23. **Charon and Hudry 1993**, "The noising method: a new method for combinatorial optimization", Oper. Res. Lett. 14:133–137. [V-title] https://portal.mardi4nfdi.de/wiki/Publication:1319680
    **Charon and Hudry 2001**, "The noising methods: a generalization of some metaheuristics", EJOR 135(1):86–101. [V] https://ideas.repec.org/a/eee/ejores/v135y2001i1p86-101.html
    Survey chapter: https://link.springer.com/doi/10.1007/978-1-4615-1507-4_12 [V-title]
    - Mechanism (from memory): run descent on data, or on move deltas, perturbed by noise whose amplitude shrinks to zero. Suitable noise laws reproduce SA and threshold accepting.
    - Transfer: noise on deltas is a temperature. Quenched noise on edge weights is different, and is EO-compatible (idea 9).

24. **Wenzel and Hamacher 1999**, "A stochastic tunneling approach for global minimization of complex potential energy landscapes", Phys. Rev. Lett. 82:3003. [V abstract] https://arxiv.org/abs/physics/9903008
    - Mechanism: a dynamically adjusted nonlinear transform of the energy with one parameter, to avoid SA freezing. The formula from memory is `f_STUN = 1 - exp(-γ(f - f0))` with f0 the best value so far.
    - Transfer: monotone, so minima are unchanged. At constant T it is a state-dependent temperature. SA only.

25. **Walshaw 2004**, "Multilevel refinement for combinatorial optimisation problems", Ann. Oper. Res. 131:325–372. [V abstract] https://ideas.repec.org/a/spr/annopr/v131y2004i1p325-37210.1023-banor.0000039525.80601.15.html
    - Mechanism: recursive coarsening gives a hierarchy of approximations, refined level by level. Tested on graph partitioning, colouring and TSP; "useful but not a panacea".
    - Transfer: the established instance-level approximation for GPP (idea 5).

Recalled only, no URL, all [unverified]:

26. Dueck and Scheuer 1990, "Threshold accepting", J. Comput. Phys. 90:161. Accept if Δ ≤ θ. Transfer: a fixed θ is a fixed plateau-creating level (idea 8).
27. Dueck 1993, "New optimization heuristics: the great deluge algorithm and the record-to-record travel", J. Comput. Phys. 104:86. Accept below a water level, or below best + D. Transfer: a walk on max(f, L); usable as a filter on EO moves.
28. Tsallis and Stariolo 1996, "Generalized simulated annealing", Physica A 233:395. Power-law acceptance. Transfer: SA only.
29. Hansmann and Wille 2002, "Global optimization by energy landscape paving", Phys. Rev. Lett. 88:068105. Energy plus a visit-histogram term. Transfer: dynamic reshaping (idea 10).
30. Li and Scheraga 1987, PNAS 84:6611; Wales and Doye 1997, J. Phys. Chem. A 101:5111 (basin hopping). Replace f(x) by the value of the local minimum reached from x. Transfer: this transformed landscape is not elementary, so averaging it is not vacuous (idea 12).
31. Addis, Locatelli and Schoen 2005, "Local optima smoothing for global optimization", Optim. Methods Softw. 20:417. Kernel-smooths the basin-hopping step function. Transfer: idea 12.
32. Piela, Kostrowicki and Scheraga 1989, J. Phys. Chem. 93:3339 (diffusion equation method). Gaussian convolution, then trace minima back. Known failure: the smoothed minimum need not track the true one (Wales and Scheraga 1999, Science 285:1368).
33. Moré and Wu 1997, "Global continuation for distance geometry problems", SIAM J. Optim. 7:814. Gaussian transform with a continuation path.
34. Mobahi and Fisher 2015, "A theoretical analysis of optimization by Gaussian continuation", AAAI; and "On the link between Gaussian homotopy continuation and convex envelopes", EMMCVPR 2015. Bounds on the continuation endpoint. Transfer: the nearest thing to a "when does it help" theorem; continuous only.
35. Hazan, Levy and Shalev-Shwartz 2016, "On graduated optimization for stochastic non-convex problems", ICML. A function class on which graduated smoothing provably converges.
36. Blake and Zisserman 1987, "Visual Reconstruction" (graduated non-convexity).
37. Rose 1998, "Deterministic annealing for clustering, compression, classification, regression, and related optimization problems", Proc. IEEE 86:2210. Minimise free energy at decreasing T; the phase transitions give natural fixed operating points for (d).
38. Peterson and Anderson 1988, Complex Systems 2:59 (mean-field annealing on graph bisection); Peterson and Söderberg 1989, Int. J. Neural Syst. 1:3; Bilbro et al. 1989, NIPS; Van den Bout and Miller 1990, "Graph partitioning using annealed neural networks", IEEE Trans. Neural Netw. 1:192. Transfer: direct ancestors of (d) on GPP itself, including a critical temperature set by the coupling-matrix spectrum.
39. Voudouris and Tsang 1999, "Guided local search and its application to the TSP", EJOR 113:469; Morris 1993, "The breakout method", AAAI. Feature penalties raised at local minima. Transfer: idea 10.
40. Hutter, Tompkins and Hoos 2002, "Scaling and probabilistic smoothing", CP; Tompkins and Hoos 2004, "Warped landscapes and random acts of SAT solving". Clause-weight dynamics as landscape warping.
41. Mladenović and Hansen 1997, "Variable neighborhood search", Comput. Oper. Res. 24:1097. Transfer: Flip against Swap is already such a change.
42. Baldassi, Ingrosso, Lucibello, Saglietti and Zecchina 2015, Phys. Rev. Lett. 115:128101; same authors 2016, "Local entropy as a measure for sampling solutions in constraint satisfaction problems", J. Stat. Mech. 023301. Local entropy as the objective. Transfer: ideas 1 and 2.
43. Baldassi, Borgs, Chayes, Ingrosso, Lucibello, Saglietti and Zecchina 2016, "Unreasonable effectiveness of learning neural networks…", PNAS 113:E7655. Coupled replicas sample the local-entropy landscape; includes replicated SA. Transfer: idea 2.
44. Chaudhari et al. 2017, "Entropy-SGD", ICLR; Chaudhari, Oberman, Osher, Soatto and Carlier 2018, "Deep relaxation: PDEs for optimizing deep neural networks". Local entropy as a smoothing with a scale parameter.
45. Budzynski, Ricci-Tersenghi and Semerjian 2019, "Biased landscapes for random constraint satisfaction problems", J. Stat. Mech. Reweighting by local freedom shifts the clustering threshold and helps SA. Transfer: idea 11.
46. Houdayer and Martin 1999, "Renormalization for discrete optimization", Phys. Rev. Lett. 83:1030. Coarse-graining with local search.
47. Krishnamurthy 1984, IEEE Trans. Comput. C-33:438 (lookahead gains); Dutt and Deng 1996, "A probability-based approach to VLSI circuit partitioning", DAC. Transfer: idea 7.
48. Boettcher and Percus 2001, "Extremal optimization for graph partitioning", Phys. Rev. E 64:026114; Middleton 2004, "Improved extremal optimization for the Ising spin glass", Phys. Rev. E 69:055701 (fitness reduced by a flip-count term). Transfer: precedent for reshaping inside EO.
49. Andrieu and Roberts 2009, "The pseudo-marginal approach for efficient Monte Carlo computations", Ann. Stat. 37:697; Ceperley and Dewing 1999, J. Chem. Phys. 110:9812; Gelfand and Mitter 1989, JOTA 62:49. Theory behind the K-rand result in section 1.
50. Hamacher and Wenzel 1999, Phys. Rev. E 59:938; Hamacher 2006, Europhys. Lett. 74:944. Stochastic-tunnelling follow-ups.

## 4. Category 3: theory of smoothing on discrete landscapes

51. **Grover 1992**, "Local search and the local structure of NP-complete problems", Oper. Res. Lett. 12:235–243. [V-title; content via item 54] https://iaorifors.com/paper/8836
    - The difference equation for TSP, graph bipartitioning, graph colouring, weight partition (and not-all-equal SAT, from memory). All local minima are at or below the mean.
    - Transfer: the root citation for section 1.

52. **Stadler 1996**, "Landscapes and their correlation functions", J. Math. Chem. 20:1–45. [V abstract] https://www.tbi.univie.ac.at/papers/Abstracts/95-07-067abs.html
    - Elementary means Laplacian eigenfunction up to a constant. Correlation functions are fixed by configuration-space geometry and the nearest-neighbour correlation.
    - Transfer: for GPP the autocorrelation is `1 - k/d`, the same for every graph (my inference). It cannot explain Random against Geometric differences.

53. **Barnes, Dimova and Dokov 2003**, "The theory of elementary landscapes", Appl. Math. Lett. 16:337–343. [V-title] https://portal.mardi4nfdi.de/wiki/Publication:1431939

54. **Whitley, Sutton and Howe 2008**, "Understanding elementary landscapes", GECCO'08. [V] https://gpbib.cs.ucl.ac.uk/gecco2008/docs/p585.pdf
    - States the neighbourhood-average formula, the ordering of minima and maxima around the mean, a plateau lemma, and the list of elementary problems, including min-cut partitioning under swap.

55. **Sutton, Howe and Whitley 2009**, "A theoretical analysis of the k-satisfiability search space", LNCS 5752:46–60. [V] https://eres.library.adelaide.edu.au/dspace/handle/2440/75348
    - MAX-k-SAT is a superposition of exactly k elementary landscapes, giving neighbourhood expectations and bounds on local maxima and plateau width.
    - Companion (GECCO 2009, title only): https://experts.umn.edu/en/publications/a-polynomial-time-computation-of-the-exact-correlation-structure-/

56. **Sutton, Howe and Whitley 2010**, "Directed plateau search for MAX-k-SAT", SoCS. [V-title; page blocked] https://ojs.aaai.org/index.php/SOCS/article/view/18168
    - From memory: uses Walsh-computed means over Hamming regions as a surrogate gradient on plateaus. This is smoothing that works because the landscape is not elementary.

57. **Chicano, Whitley and Alba 2011**, "A methodology to find the elementary landscape decomposition of combinatorial optimization problems", Evol. Comput. 19(4):597–637. [V] https://riuma.uma.es/xmlui/handle/10630/8166?show=full

58. **Whitley, Sutton, Ochoa and Chicano 2014**, "The component model for elementary landscapes and partial neighborhoods", Theor. Comput. Sci. [V] https://www.cs.stir.ac.uk/~goc/papers/tcs2014-partial-elementary.pdf
    - Proves TSP, weighted colouring and min graph bisection elementary. Averages over partial neighbourhoods "depend locally on x" and are not elementary.
    - Transfer: averaging over a graph-dependent subset of moves is the minimal way to make averaging non-trivial (idea 6).

59. **Chicano, Sutton, Whitley and Alba (c. 2013–15)**, "Fitness probability distribution of bit-flip mutation", arXiv:1309.2979. [V] https://arxiv.org/pdf/1309.2979
    - The low-pass formula quoted in section 1; sphere eigenvalues are Krawtchouk entries.

60. **Chicano, Daolio, Ochoa, Vérel, Tomassini and Alba 2012**, "Local optima networks, landscape autocorrelation and heuristic search performance", arXiv:1210.4021. [V] https://arxiv.org/pdf/1210.4021
    - On 600 small QAP instances: autocorrelation length correlates inversely with the number of local optima (about -0.37 to -0.72) and with SA hit rate, but hardly with a genetic algorithm.

61. **Chicano, Luque and Alba 2011**, "Elementary components of the quadratic assignment problem", arXiv:1109.4875. [V-title] https://arxiv.org/pdf/1109.4875

62. **Stadler and Happel 1992**, "Correlation structure of the landscape of the graph-bipartitioning problem", J. Phys. A 25:3103. [V abstract] https://www.tbi.univie.ac.at/papers/Abstracts/92-01-002abs.html
    **Angel and Zissimopoulos 1998**, "Autocorrelation coefficient for the graph bipartitioning problem", Theor. Comput. Sci. 191:229–243. [V bib] https://ftp.math.utah.edu/pub/tex/bib/idx/tcs1995/191/1/229-243.html
    - GPP-specific ruggedness theory.

63. **Merz and Freisleben 2000**, "Fitness landscapes, memetic algorithms, and greedy operators for graph bipartitioning", Evol. Comput. 8:61–91. [V-title] https://bvbvf1.bib-bvb.de/vufind/PrimoRecord/cdi_pubmed_primary_10753231
    - From memory: structure depends strongly on graph type and density.

64. **Vazquez Alferez and co-author (2024)**, "When is local search both effective and efficient?", arXiv:2410.02634. [V] https://arxiv.org/pdf/2410.02634
    - Defines smooth, semismooth and conditionally-smooth landscapes. Random ascent, SA and Kernighan–Lin are efficient on the last class; steepest ascent can be super-polynomial.
    - Transfer: a rigorous target for what a transformation should produce.

65. **Disambiguation.** "Smoothed complexity" of local max-cut means random perturbation of the instance, not landscape smoothing. Titles seen: https://arxiv.org/pdf/2211.07547 and https://arxiv.org/abs/2310.19594

66. [unverified] O'Donnell 2014, "Analysis of Boolean Functions" (the noise operator); Weinberger 1990, Biol. Cybern. 63:325 (autocorrelation as ruggedness); Krakhofer and Stadler 1996, Europhys. Lett. 34:85 (local minima in graph bipartitioning).

I found no paper that states "neighbourhood-average smoothing is vacuous on elementary landscapes" in those words. It follows immediately from items 51–54 and 59, and it looks like a small, citable observation for the thesis.

## 5. Category 4: negative and limiting results

- **Greedy smoothing alone is weak.** Dong et al. (item 9): 5.9–15.2% excess for the greedy version against 0.7–1.6% once acceptance is stochastic.
- **With stochastic search, the smoothing level behaves like a temperature.** Hasegawa and Hiramatsu (items 10–11): the hybrid resembles SA, has an optimal level, and is sensitive around it. The reported benefit is a wider workable temperature range.
- **Smoothing can hurt.** Wang et al. (item 15): worse than plain iterated local search on 9/10 instances with a badly chosen toy problem. Shi et al. (item 13): more local optima on some non-Euclidean instances. Leleu et al. (item 16): non-monotonic in mixing strength.
- **Learned guidance is not clearly better than trivial priors.** Items 19 and 20.
- **Smoothing is absent from a major TSP survey.** Rego, Gamboa, Glover and Osterman 2011, EJOR 211:427–441 [V: none of Gu, Huang, Coy or "smoothing" appear]. https://leeds-faculty.colorado.edu/glover/fred%20pubs/429%20-%20TSP%20-%20problem%20heuristics%20-%20leading%20methods,%20implementations,%20latest%20advances.pdf
- **For GPP specifically:** exact averaging is provably vacuous, and Gu–Huang on 0/1 graphs is affine (section 1).
- [unverified] Johnson and McGeoch 1997 (TSP local-optimisation chapter) is, from memory, sceptical of Gu–Huang's competitiveness. Hasegawa 2011, Phys. Rev. E 83:036708, on optimal constant temperature for Metropolis on TSP, is worth checking.

I found no paper testing search-space smoothing on graph partitioning or bisection in any form.

## 6. Taxonomy of smoothing mechanisms

| Level | Examples | Linear in f? | Static, scheduled or adaptive |
|---|---|---|---|
| Instance | Gu–Huang, Schneider, Coy, Dong (VLSI), convex mixing with a toy instance, data noising, multilevel coarsening, layered lifts | Linear in f but a *different* function; not affine in f in general | Usually scheduled; toy mixing is adaptive |
| Objective | Neighbourhood, heat-kernel or noise-operator averages | Linear and uniform: low-pass filter, affine on elementary landscapes | Any |
| Objective | Stochastic tunnelling, Tsallis | Nonlinear monotone: minima kept, barriers reshaped | Adaptive (best-so-far) |
| Objective | Local entropy / free energy, min-filter, basin-hopping transform, feature penalties | Nonlinear, non-monotone: minima change | Scoped, or adaptive |
| Representation | Continuous relaxation, mean-field and deterministic annealing, coupled replicas, cluster variables | n/a | Usually scheduled |
| Acceptance rule | Temperature, threshold accepting, great deluge, record-to-record, noisy evaluation | Induces an effective objective | Fixed level is natural |

Where the student's variants sit:
- (a) is instance-level and scheduled, and affine on 0/1 graphs.
- (b) is acceptance-level, and induces a nonlinear soft-min objective tied to T.
- (c) is objective-level, linear and uniform, hence affine.
- (d) is representation-level and scheduled.

## 7. Candidate new ideas for GPP

All are my inferences from the cited sources unless stated. "Level" is the fixed parameter the advisor asked for.

1. **Exact radius-1 local free energy.** `F(x) = f(x) - (1/β_s) log mean_v exp(-β_s Δ_v(x))`.
   - Sources: items 42–44; the K-rand analysis in section 1.
   - Level: β_s, independent of T. β_s → 0 recovers the vacuous average; β_s → ∞ is a one-step lookahead.
   - Why: it is K-rand with K=1 without the noise, and with smoothing decoupled from temperature. It is computable from gain-bucket counts.
   - EO: yes. Rank vertices by their gain in F.

2. **Coupled replicas (robust ensemble).** Run y copies with an attraction term toward their centre.
   - Sources: item 43.
   - Level: y and coupling γ.
   - Caveat: GPP has a global-flip symmetry, so fix one vertex's side or couple on |overlap|.
   - EO: yes. Add γ × (agreement with the replica majority) to each vertex fitness.

3. **Elite-centred unimodal mixing.** `g = (1-λ) f + λ c · Hamming(x, x*)`, with x* an elite partition refreshed periodically.
   - Sources: items 13–15.
   - Level: λ (Shi et al. found λ ≤ 0.1 is the useful range on TSP).
   - Caveat: this intensifies as much as it smooths; the toy choice matters (item 15).
   - EO: yes. A per-vertex field term.

4. **Instance-graph diffusion.** Replace the adjacency by a smoothed weight matrix: a heat kernel of the graph Laplacian, a 2-hop mixture `(1-λ)A + λA²`, or a low-rank spectral approximation.
   - Sources: items 1–4 (instance-level idea); spectral bisection for the low-rank end.
   - Level: t, λ or rank.
   - Why: it is the non-degenerate GPP analogue of Gu–Huang.
   - EO: yes. Fitness from weighted good-edge fraction.

5. **Fixed coarsening level.** Run SA or EO for the whole budget on a graph contracted by ℓ levels of matching, then project and refine.
   - Sources: item 25; item 46.
   - Level: ℓ.
   - EO: yes, on the weighted coarse graph.

6. **Graph-local lookahead averaging.** Score a move of v by `Δ_v` plus a times the mean (or soft-min) of follow-up gains of v's graph neighbours.
   - Sources: item 58; item 47.
   - Level: a.
   - Why: the kernel depends on the instance graph, so it is not affine in f.
   - EO: yes. It is a per-vertex quantity.

7. **Time-smoothed or probabilistic fitness.** Replace each vertex's fitness by an exponential moving average, or by an expected gain given neighbours' estimated move probabilities.
   - Sources: item 47; item 38.
   - Level: averaging factor ρ.
   - EO: yes. This is the most EO-native option.

8. **Fixed-threshold acceptance.** Accept iff `f(y) ≤ f(x) + θ`, or iff `f(y) ≤ f_best + D`.
   - Sources: items 26–27.
   - Level: θ or D.
   - EO: partly. Use it as a deterministic filter on EO-proposed moves, in the existing EO-SA slot.

9. **Quenched edge-weight noise.** Weights `1 + ρ ξ_ij`, redrawn every R steps.
   - Sources: item 23.
   - Level: ρ and R.
   - Note: noise on deltas would just be a temperature; quenched noise is not.
   - EO: yes. It gives EO a noise parameter besides τ.

10. **Feature penalties and ageing.** Add `λ Σ_e p_e [e is cut]` with penalties raised at local minima and decayed, or subtract a flip-count term from fitness.
    - Sources: items 39–40; item 48 (Middleton).
    - Level: λ and decay.
    - EO: yes.

11. **Plateau-width bias.** `g = f - b · #{v : Δ_v ≤ θ}`, rewarding states with many free vertices.
    - Sources: item 45; item 42.
    - Level: b.
    - EO: weak. Suited to SA or the EO-SA acceptance step.

12. **Averaging on the basin-transformed landscape.** Apply K-rand or W-Avg to L(x), the cost of the local optimum reached from x, across K kicks.
    - Sources: items 30–31.
    - Level: K and kick size.
    - Why: L is not elementary, so the student's own (b) and (c) become non-vacuous here.
    - EO: no. EO can serve as the kick generator.

13. **Layered lift.** Run unchanged SA or EO on M rewired copies of the graph, then read out one layer or a majority.
    - Sources: item 16.
    - Level: M and kernel width.
    - EO: yes.

14. **Fixed-β continuous relaxation near the mean-field critical point.** Run (d) at a fixed β just past the first bifurcation.
    - Sources: items 37–38.
    - Level: β relative to its critical value.
    - EO: possibly. Rank soft spins by local frustration and resample the worst.

**Tiny sanity check (exploratory only):** n=16, four graphs, greedy descent on the transformed landscape and then on the true one.
- Exact averaging: attractor counts unchanged, as predicted (control).
- Idea 1 at β_s = 2: attractors fell from 38 / 62 / 24 / 10 to 6 / 4 / 4 / 4. The fraction of starts reaching the global optimum rose from 0.43 / 0.29 / 0.41 / 0.48 to 0.64 / 0.88 / 0.71 / 0.71.
- Idea 4: attractors fell to 4–16 in every case, but success was mixed. It fell below baseline on both random graphs for some settings (as low as 0.19, and 0.00 in one case). On one of the two geometric graphs it improved at every setting (up to 1.00); on the other it fell at every setting (as low as 0.14). The smoothed optimum often does not track the true one, matching the Euclidean / non-Euclidean split in item 13.

**Suggested narrowing (my inference):** idea 1 and one instance-level method (4 or 5). Idea 1 has a clean theoretical link to the K-rand result, a single fixed level independent of T, and an EO form. Instance-level methods are EO-compatible by construction. Use exact averaging as a null control: smoothed SA at T must coincide with plain SA at `T/(1 - k/d)`.