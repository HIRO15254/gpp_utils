# Landscape smoothing / transformation outside GPP — survey and transfer ideas

## Read this first

- **Coverage limit.** The shared web-search budget (200 calls) ran out after about 120 of my queries, and the fetch budget ran out shortly after. All named classics in your six categories were checked. The final keyword sweeps for 2023–2026 work ("landscape smoothing" in discrete optimisation, QAP-specific smoothing, Lagrangian/penalty-homotopy classics) could not be run. A follow-up message can continue the search.
- **Tags.** [A] = I read the abstract or page this session. [S] = title and URL came back from a search; the summary is from my own knowledge of the paper. [unverified] = recalled only.
- **URLs** are only ones returned by a search or fetch this session.
- **Venue details** (volume, pages) are from memory unless tagged [A].
- **"GPP:"** lines and the whole final section are my inference unless I say a paper claims it.
- No files were written.

Three findings shape the ranking in the final section:
1. **Uniform configuration-space smoothing is vacuous for the cut (my derivation).** Averaging the cut over independent spin flips with rate p gives (1−2p)²·cut + const, and the balance penalty (Σs)² rescales by the same factor, so move ranking is unchanged. Smoothing for GPP has to be nonlinear in energy, structured by the graph, or dynamic.
2. **Gu–Huang-style flattening is vacuous on an unweighted graph under exact balance (my derivation).** Weights a on edges and b on non-edges give (a−b)·cut + const. The GPP analogue of "distance" has to be graph distance.
3. **Stillinger & Weber (1988) applied their hypersurface-deformation strategy to graph partitioning** [A]. Your colleague covering GPP literature should know about it.

---

## 1. SAT / MAX-SAT / CSP

**1.1 Morris (1993). "The Breakout Method for Escaping from Local Minima." AAAI-93.** https://mlanthology.org/aaai/1993/morris1993aaai-breakout [S]
At a local minimum, the weights of currently violated constraints are raised until the state is no longer a minimum; search follows the weighted cost. Reported to solve hard 3-SAT and colouring instances that plain min-conflicts could not.
GPP: weight the cut edges and bump them when SA or EO stalls.

**1.2 Selman & Kautz (1993). "Domain-Independent Extensions to GSAT." IJCAI-93.** https://ijcai.org/proceedings/1993/41 [S]
**Frank (1997). "Learning Short-Term Weights for GSAT." IJCAI-97.** https://ijcai.org/proceedings/1997/57 [S]
Selman & Kautz increment the weight of clauses left unsatisfied at the end of a try. Frank updates after every flip and adds multiplicative decay, so weights hold only recent history; this is the first form of "smoothing".
GPP: exponential forgetting of edge weights; the decay rate is the smoothness dial.

**1.3 Wah & Shang (1997). "Discrete Lagrangian-Based Search for Solving MAX-SAT Problems." IJCAI-97.** https://ijcai.org/proceedings/1997/56 [S]
**Wu & Wah (2000). "An Efficient Global-Search Strategy in Discrete Lagrangian Methods for Solving Hard Satisfiability Problems." AAAI-00.** https://mlanthology.org/aaai/2000/wu2000aaai-efficient [S]
DLM treats clause weights as Lagrange multipliers and searches for discrete saddle points, with periodic multiplier reduction. Later versions add trap-escaping and distance penalties against revisiting.
GPP: treat the balance constraint and persistently cut edges as multipliers updated by a subgradient rule.

**1.4 Schuurmans, Southey & Holte (2001). "The Exponentiated Subgradient Algorithm for Heuristic Boolean Programming." IJCAI-01.** https://ijcai.org/proceedings/2001/48 [S]
ESG multiplies the weights of unsatisfied clauses and smooths all weights toward their mean at each update. Strong step performance but costly per step.
GPP: multiplicative edge weights with mean-reversion; the mean-reversion keeps the energy scale fixed, which matters for constant-T SA.

**1.5 Hutter, Tompkins & Hoos (2002). "Scaling and Probabilistic Smoothing: Efficient Dynamic Local Search for SAT." CP 2002.** https://www.cs.ubc.ca/~hoos/Publ/cp02-saps.pdf [S]
SAPS scales weights of unsatisfied clauses (w ← α·w) at local minima and smooths (w ← ρ·w + (1−ρ)·mean) only with probability P_smooth. It matches ESG's search quality at far lower cost per step.
GPP: direct template; (α, ρ, P_smooth) carry over to cut-edge weights.

**1.6 Thornton, Pham, Bain & Ferreira (2004). "Additive versus Multiplicative Clause Weighting for SAT." AAAI-04.** https://mlanthology.org/aaai/2004/thornton2004aaai-additive [S]
PAWS adds 1 to false-clause weights at local minima and, after every MaxInc increases, decrements all weights above 1. It also allows flat moves with a fixed probability. Additive weighting was reported to scale better on larger, harder instances.
GPP: integer weights keep bucket-based gain structures usable; the flat-move probability is a separate plateau dial.

**1.7 Tompkins & Hoos (2004). "Warped Landscapes and Random Acts of SAT Solving."** https://www.cs.ubc.ca/~hoos/Publ/TomHoo04.pdf [A]
The weights SAPS has learned do not make an instance easier: reusing final weights, permuting them, or using random weights all perform about like unit weights. The benefit comes from dynamic escape (diversification), with smoothing limiting long-term side effects.
GPP: a frozen warped landscape should not be expected to help. "Fixed smoothness" for weighting means fixed parameters, and the frozen-weights ablation should be run.

**1.8 Ishtaiwi, Thornton, Sattar & Pham (2005). "Neighbourhood Clause Weight Redistribution in Local Search for SAT." CP 2005.** https://dblp1.uni-trier.de/rec/conf/cp/IshtaiwiTSP05.html [S]
DDFW moves weight from satisfied neighbouring clauses to false clauses instead of adding weight globally. Total weight is conserved and no separate smoothing step is needed.
GPP: move weight from uncut edges to adjacent cut edges; conservation keeps the temperature scale stable.

**1.9 Cai & Su (2013). "Local search for Boolean Satisfiability with configuration checking and subscore." Artificial Intelligence.** https://dblp.dagstuhl.de/rec/html/journals/ai/CaiS13 [S]
**Cai & Su (2013). "Comprehensive Score: Towards Efficient Local Search for SAT with Long Clauses." IJCAI-13.** https://ijcai.org/proceedings/2013/80 [S]
Smoothed clause weighting is combined with configuration checking (a variable may flip only if a neighbour changed since its last flip). A second-level score, counting clauses that move between once- and twice-satisfied, is added to the ordinary score.
GPP: the second-level score is a discrete look-ahead that smooths gains; it suggests a neighbour-averaged gain as a tie-breaker.

**1.10 Balint & Schöning (2012). "Choosing Probability Distributions for Stochastic Local Search and the Role of Make versus Break." SAT 2012.** https://link.springer.com/doi/10.1007/978-3-642-31612-8_3 (PDF read: https://www.uni-ulm.de/fileadmin/website_uni_ulm/iui.inst.190/Mitarbeiter/balint/SAT2012.pdf) [A]
probSAT picks the variable with probability proportional to a simple function of make and break, either polynomial (ε+make)^cm/(ε+break)^cb or exponential. Break matters far more than make, and make can almost be ignored.
GPP: the closest SAT relative of τ-EO selection. It suggests value-based selection with an offset ε, and a "break-only" fitness (same-side neighbour count).

**1.11 Frank, Cheeseman & Stutz (1997). "When Gravity Fails: Local Search Topology." JAIR.** https://arxiv.org/pdf/cs/9712101 [S]
GSAT landscapes are dominated by plateaus; most "local minima" are benches with exits, and search time is mostly plateau traversal.
GPP: integer cuts on sparse graphs produce the same plateau-dominated picture, so how ΔE = 0 moves are handled is a first-order design choice.

**1.12 Braunstein, Mézard & Zecchina (2005). "Survey propagation: an algorithm for satisfiability." Random Structures & Algorithms.** https://arxiv.org/abs/cs/0212002 [S]
Message passing estimates each variable's bias across solution clusters; the most biased variables are fixed (decimation) and the reduced instance is passed to local search.
GPP: freeze vertices that agree across many independent runs and search the reduced graph (compare 6.2).

**1.13 Ercsey-Ravasz & Toroczkai (2011). "Optimization hardness as transient chaos in an analog approach to constraint satisfaction." Nature Physics.** https://arxiv.org/pdf/1208.0526 [S]
**Molnár, Kovács, Toroczkai & Ercsey-Ravasz (2018). "A continuous-time MaxSAT solver with high analog performance." Nature Communications.** https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6242876/ [S]
Continuous spins follow gradient flow on a clause-weighted energy while each clause's weight grows exponentially as long as it is unsatisfied. The coupled system has no trapping local minima; hardness shows up as transient chaos. The 2018 paper extends this to MaxSAT.
GPP: the continuous-time limit of edge weighting; exponential growth of the weight of long-cut edges is the simplest discrete imitation.

**1.14 Kyrillidis, Shrivastava, Vardi & Zhang (2020). "FourierSAT: A Fourier Expansion-Based Algebraic Framework for Solving Hybrid Boolean Constraints." AAAI-20.** https://arxiv.org/abs/1912.01032v2 [S]
Each constraint is replaced by its Walsh–Fourier multilinear expansion and the sum is minimised by projected gradient on [−1,1]^n with restarts. It handles cardinality and XOR constraints natively.
GPP: the multilinear extension of the cut is the mean-field energy; the bisection constraint is a cardinality constraint with a known expansion.

**1.15 Budzynski, Ricci-Tersenghi & Semerjian (2019). "Biased landscapes for random constraint satisfaction problems." J. Stat. Mech.** https://arxiv.org/abs/1811.01680v2 [A]
**Cavaliere & Ricci-Tersenghi (2023). "Biased thermodynamics can explain the behaviour of smart optimization algorithms that work above the dynamical threshold." arXiv:2303.14879.** https://ar5iv.labs.arxiv.org/html/2303.14879 [A]
Solutions are reweighted non-uniformly by a local bias. For small k this pushes the clustering (dynamic) transition to higher constraint density, and simulated annealing on the biased measure performs better. The 2023 paper optimises the bias for continuous colouring: predicted threshold about 37.71 versus 34.63 for the uniform measure.
GPP: add a fixed entropic bias to the energy, for example a bonus per zero-gain vertex. This is a static, fixed-parameter transformation.

**1.16 Baldassi, Ingrosso, Lucibello, Saglietti & Zecchina (2016). "Local entropy as a measure for sampling solutions in constraint satisfaction problems." (J. Stat. Mech., from memory.)** https://arxiv.org/pdf/1511.05634 [A]
The energy is replaced by local entropy: the number of solutions within a given Hamming distance. Entropy-driven Monte Carlo estimates it by belief propagation and runs zero-temperature Metropolis on it. On the binary perceptron it reaches solutions in polynomially many steps where energy-based SA scales exponentially or fails.
GPP: the principled nonlinear smoothing for discrete landscapes; the cheap implementation is replicated SA (4.8).

In passing: Angelini et al. (2025), "Algorithmic thresholds in combinatorial optimization depend on the time scaling," https://arxiv.org/abs/2504.11174 [A]. SA thresholds on random K-SAT depend on whether run time is linear, quadratic or cubic in N; relevant when comparing "long runs" across N = 500–8000.

---

## 2. MAX-CUT / QUBO / Ising

**2.1 Hopfield & Tank (1985). "'Neural' computation of decisions in optimization problems." Biological Cybernetics.** https://link.springer.com/content/pdf/10.1007/BF00339943.pdf [S]
Binary variables become analog neurons with sigmoid gain, descending an energy with constraint penalties. Low gain gives a smooth landscape; high gain recovers the discrete one.
GPP: gain (inverse temperature) is the oldest smoothness dial for a ±1 partition vector.

**2.2 Peterson & Anderson (1988). "Neural networks and NP-complete optimization problems; a performance study on the graph bisection problem." Complex Systems 2.** https://www.complex-systems.com/abstracts/v02_i01_a05 [S]
**Bilbro et al. (1988). "Optimization by Mean Field Annealing." NIPS 1.** https://papers.nips.cc/paper/1988/hash/ec5decca5ed3d6b8079e2e7e7bacc9f2-Abstract.html [S]
**Van den Bout & Miller (1990). "Graph partitioning using annealed neural networks." IEEE Trans. Neural Networks.** https://www.bohrium.com/paper-details/graph-partitioning-using-annealed-neural-networks/812461712090333185-13751 [S]
Mean-field annealing iterates m_i = tanh(h_i/T) with a balance term. There is a critical temperature below which a non-trivial solution appears; reported quality is close to SA at lower cost.
GPP: these are GPP papers, so smoothing by mean field is not new for GPP. Cite in passing; your colleague may already have them.

**2.3 Burer, Monteiro & Zhang (2002). "Rank-Two Relaxation Heuristics for MAX-CUT and Other Binary Quadratic Programs." SIAM J. Optim.** https://epubs.siam.org/doi/10.1137/S1052623400382467 [S]
Each ±1 spin is relaxed to an angle and Σ w_ij cos(θ_i−θ_j) is minimised without constraints. Cuts are extracted by sweeping a dividing line, with perturbed restarts. It beat SDP-plus-rounding on large sparse graphs. From memory, the released code also handles bisection.
GPP: XY-spin relaxation of the bisection energy; sweeping the dividing line can be made to pick the balanced cut.

**2.4 Boumal, Voroninski & Bandeira (2016). "The non-convex Burer-Monteiro approach works on smooth semidefinite programs." NeurIPS.** https://papers.nips.cc/paper/2016/hash/3de2334a314a7a72721f1f74a6cb4cee-Abstract.html [S]
**Mei, Misiakiewicz, Montanari & Oliveira (2017). "Solving SDPs for synchronization and MaxCut problems via the Grothendieck inequality." COLT.** https://proceedings.mlr.press/v65/mei17a.html [A]
**Rakoto Endor & Waldspurger (2024). "Benign landscape for Burer-Monteiro factorizations of MaxCut-type semidefinite programs." arXiv:2411.03103.** https://arxiv.org/abs/2411.03103 [A]
Boumal et al.: with rank p where p(p+1)/2 > n, almost all instances have no spurious second-order critical points. Mei et al.: any local maximiser of the rank-k problem is a (1 − 1/(k−1)) × 0.878 approximation of MaxCut. Endor & Waldspurger give a sharp conditioning criterion on the Laplacian for a benign landscape.
GPP: spin dimension k is a discrete smoothness ladder with theory attached: k = 1 is Ising, and larger k is provably more benign.

**2.5 Kadowaki & Nishimori (1998). "Quantum annealing in the transverse Ising model." Phys. Rev. E.** https://arxiv.org/abs/cond-mat/9804280 [S]
**Santoro, Martoňák, Tosatti & Car (2002). "Theory of Quantum Annealing of an Ising Spin Glass." Science.** https://arxiv.org/abs/cond-mat/0205280 [S]
A transverse field lets the state tunnel through thin barriers and is reduced to zero. Path-integral Monte Carlo of the quantum system (coupled Trotter replicas) gave better residual-energy scaling than classical SA on a 2D spin glass.
GPP: simulated quantum annealing is replica-coupled SA; the transverse field is the smoothness, and a fixed field is a well-defined stationary ensemble.

**2.6 Houdayer (2001). "A cluster Monte Carlo algorithm for 2-dimensional spin glasses." EPJ B.** https://arxiv.org/abs/cond-mat/0101116 [S]
**Zhu, Ochoa & Katzgraber (2015). "Efficient Cluster Algorithm for Spin Glasses in Any Space Dimension." PRL 115, 077201.** https://arxiv.org/abs/1501.05630v2 [A]
Two replicas at the same temperature are compared; a connected cluster of sites where they disagree is flipped in both, which conserves the total energy and is a rejection-free non-local move. The 2015 extension reports at least an order of magnitude faster thermalisation, growing with size, in 2D, 3D and Chimera.
GPP: exchange disagreement clusters between two partitions. The cut sum is conserved, but balance must be repaired (my observation).

**2.7 Inagaki et al. (2016). "A coherent Ising machine for 2000-node optimization problems." Science.** https://authors.library.caltech.edu/86952/ [S]
Optical parametric oscillator pulses with measurement feedback implement soft spins whose amplitudes bifurcate as the pump is raised; demonstrated on 2000-node MAX-CUT.
GPP: pump strength is a continuous dial from a single-well (convex) to a double-well landscape.

**2.8 King, Bernoudy, King, Berkley & Lanting (2018). "Emulating the coherent Ising machine with a mean-field algorithm." arXiv:1806.08422.** https://arxiv.org/abs/1806.08422 [A]
A simple noisy mean-field annealing matches the coherent Ising machine's performance scaling and runs about 20 times faster. (Mechanism from memory: normalised local field plus Gaussian noise, passed through tanh, relaxed toward the new value.)
GPP: under 50 lines of code; local fields are the existing per-vertex gains, and the balance term costs O(1) per update via the running sum.

**2.9 Tiunov, Ulanov & Lvovsky (2019). "Annealing by simulating the coherent Ising machine." (Optics Express, from memory.)** https://arxiv.org/pdf/1901.08927 [S]
Gradient dynamics on continuous amplitudes with clipping walls, noise, and a time-dependent pump.
GPP: same as 2.8; a soft-spin baseline to compare with SA and EO.

**2.10 Leleu, Yamamoto, McMahon & Aihara (2019). "Destabilization of local minima in analog spin systems by correction of amplitude heterogeneity." PRL 122, 040607.** https://arxiv.org/abs/1810.12565v2 [S]
**Leleu, Khoyratee, Levi, Hamerly, Kohno & Aihara (2021). "Scaling advantage of chaotic amplitude control for high-performance combinatorial optimization." Commun. Phys. 4, 266.** https://www.nature.com/articles/s42005-021-00768-0.pdf [A]
Each spin gets an error variable that rescales its coupling until all amplitudes are equal; this destabilises local minima of the soft-spin system. The 2021 paper reports smaller scaling exponents for time-to-solution than noisy mean-field annealing and the simulated coherent Ising machine on SK instances.
GPP: a per-vertex analogue of clause weights; a vertex that stays frustrated has its local field amplified.

**2.11 Goto, Tatsumura & Dixon (2019). "Combinatorial optimization by simulating adiabatic bifurcations in nonlinear Hamiltonian systems." Science Advances.** https://www.pubmed.gov/31016238/ [S]
**Goto et al. (2021). "High-performance combinatorial optimization based on classical mechanics." Science Advances.** https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11323291/ [S]
**Goto, Hidaka & Tatsumura (2025). "Edge-of-chaos enhanced quantum-inspired algorithm for combinatorial optimization." arXiv:2508.17655.** https://arxiv.org/abs/2508.17655 [A]
Simulated bifurcation integrates Hamiltonian dynamics of oscillators with positions and momenta while a bifurcation parameter is raised; ballistic and discrete variants add walls and discretised coupling. The 2025 paper gives each oscillator nonlinear control of its bifurcation parameter and reports the biggest gains near the chaos–order boundary.
GPP: inertia is a temporal smoothing of the gains; the bifurcation parameter is the smoothness.

**2.12 Okuyama, Sonobe, Kawarabayashi & Yamaoka (2019). "Binary optimization by momentum annealing." (Phys. Rev. E 100, 012111, from memory.)** https://rd.hitachi.co.jp/_ct/17700507 (Hitachi page with this title; bibliographic details not confirmed) [S]
**Fukushima-Kimura, Kamijima, Kawamura & Sakai (2022). "Stochastic optimization: Glauber dynamics versus stochastic cellular automata." arXiv:2211.06809.** https://arxiv.org/abs/2211.06809 [A]
All spins update in parallel on a doubled (bipartite) system with a self-coupling "momentum" term that pins each spin to its previous value; the pinning is annealed. The 2022 paper compares stochastic cellular automata with Glauber dynamics on max-cut, TSP and spin glasses; the ε-variant was best throughout.
GPP: the pinning term is a fixed-strength memory; the same idea gives an exponential-moving-average fitness for EO.

**2.13 Kuroki, Chu, Motomura & Kawamura (2025). "Annealed Mean Field Descent Is Highly Effective for Quadratic Unconstrained Binary Optimization." arXiv:2504.08315.** https://arxiv.org/abs/2504.08315 [A]
**Shen, Pan, Wang, Men, Xu, Yung & Zhang (2024/2025). "Free-Energy Machine for Combinatorial Optimization." arXiv:2412.09285; Nature Computational Science.** https://arxiv.org/abs/2412.09285 [A]
The first minimises the mean-field KL divergence directly, not the usual self-consistent equations, and reports wins over QUBO solvers on five benchmarks. The second minimises a variational free energy by automatic differentiation and is tested on max-cut, **balanced minimum cut** and max-k-SAT up to millions of variables.
GPP: the Free-Energy Machine is the current mean-field baseline that already covers balanced min-cut; your colleague should check it.

**2.14 Schuetz, Brubaker & Katzgraber (2022). "Combinatorial optimization with physics-inspired graph neural networks." Nature Machine Intelligence.** https://arxiv.org/abs/2107.01188 [S]
**Angelini & Ricci-Tersenghi (2022). "Modern graph neural networks do worse than classical greedy algorithms in solving combinatorial optimization problems like maximum independent set."** https://arxiv.org/abs/2206.13211v2 [S]
**Boettcher (2022). "Inability of a graph neural network heuristic to outperform greedy algorithms in solving combinatorial optimization problems."** https://arxiv.org/abs/2210.00623v1 [S]
A graph neural network outputs soft assignments and is trained on the relaxed QUBO energy. The two critiques show that simple greedy algorithms, and EO in Boettcher's comparison (from memory), do as well or better at far lower cost.
GPP: any relaxation-based smoother must be benchmarked against greedy, SA and EO at equal CPU time.

**2.15 Karalias & Loukas (2020). "Erdős Goes Neural: an Unsupervised Learning Framework for Combinatorial Optimization on Graphs." NeurIPS.** https://arxiv.org/abs/2006.10643v3 [A]
**Ichikawa (2024). "Controlling Continuous Relaxation for Combinatorial Optimization." NeurIPS.** https://arxiv.org/abs/2309.16965 [A]
**Sanokowski, Berghammer, Hochreiter & Lehner (2023). "Variational Annealing on Graphs for Combinatorial Optimization." NeurIPS.** https://arxiv.org/abs/2311.14156v1 [S]
Karalias & Loukas train a distribution over sets with a probabilistic penalty loss and test on maximum clique and local graph clustering. Ichikawa adds a penalty whose weight first favours continuous solutions, smoothing the non-convexity, and later forces discreteness. Sanokowski et al. anneal an entropy term in a variational objective.
GPP: the Ichikawa schedule works without any neural network: add an anisotropy or entropy term to a soft-spin SA and vary its sign and size.

**2.16 Marwaha (2021). "Local classical MAX-CUT algorithm outperforms p=2 QAOA on high-girth regular graphs." Quantum 5, 437.** https://quantum-journal.org/papers/q-2021-04-20-437/ [S]
A local classical rule, where each vertex's update depends on a bounded neighbourhood, beats depth-2 QAOA. It follows Hastings's earlier bounded-depth classical algorithms.
GPP: low relevance; it supports k-hop gain rules as cheap smoothed moves.

---

## 3. Molecular / cluster / protein structure optimisation

**3.1 Li & Scheraga (1987). "Monte Carlo-minimization approach to the multiple-minima problem in protein folding." PNAS.** https://pmc.ncbi.nlm.nih.gov/articles/PMC299132 [S]
**Wales & Doye (1997). "Global Optimization by Basin-Hopping and the Lowest Energy Structures of Lennard-Jones Clusters." J. Phys. Chem. A.** https://arxiv.org/abs/cond-mat/9803344 [S]
**Doye & Wales (1998). "Thermodynamics of Global Optimization." PRL.** https://arxiv.org/abs/cond-mat/9709019 [S]
The energy at each point is replaced by the energy of the local minimum reached from it (a staircase of plateaus), and constant-temperature Metropolis runs on the transformed surface. The 1998 paper explains the success: the transformation broadens the thermodynamic transitions, so the global minimum has appreciable weight at temperatures where barriers are still crossable.
GPP: the cleanest precedent for constant-temperature search on a transformed landscape, which is the thesis's SA setting.

**3.2 Stillinger & Weber (1988). "Nonlinear optimization simplified by hypersurface deformation." J. Stat. Phys. 52, 1429–1445.** https://link.springer.com/article/10.1007/BF01011658 [A]
**Head-Gordon, Stillinger & Arrecis (1991). "A strategy for finding classes of minima on a hypersurface: implications for approaches to the protein folding problem." PNAS 88, 11076.** https://pmc.ncbi.nlm.nih.gov/articles/PMC53076 [A]
The "ant-lion" strategy alternates shape changes of the cost surface, which distend the basins of low-lying minima, with steepest descent, so that search concentrates on a small relevant subset of minima. The 1988 abstract lists applications to **graph partitioning**, TSP and layout. The 1991 paper uses transferable penalty functions so that only the native minimum survives.
GPP: a direct historical precedent on GPP itself. The deformation is a continuous relaxation with adjustable terms (details from memory).

**3.3 Piela, Kostrowicki & Scheraga (1989). "On the multiple-minima problem in the conformational analysis of molecules: deformation of the potential energy hypersurface by the diffusion equation method." J. Phys. Chem. 93, 3339–3346.** https://scilit.com/publications/e1c084499fead781c2eeef55808f68ae [A, record only]
The potential is evolved under the diffusion equation, which is Gaussian convolution; shallow minima merge and disappear. The survivor is tracked back as diffusion time goes to zero. Follow-up tests on Lennard-Jones clusters (Kostrowicki et al. 1991 [unverified]) showed the tracked minimum is not always the global one.
GPP: literal diffusion on the vertex graph, heat kernel exp(−tL) applied to the coupling matrix, is the analogue that is not vacuous.

**3.4 Pillardy & Piela (1995). "Molecular Dynamics on Deformed Potential Energy Hypersurfaces." J. Phys. Chem.** https://biohpc.cornell.edu/staff/jarekp/paper_004.htm [S]
Dynamics is run on a deformed surface; the distance-scaling deformation (introduced here, as I recall) stretches the range of pair interactions so atoms "see" further.
GPP: for geometric graphs, enlarge the connection radius or use a soft distance kernel, then shrink back.

**3.5 Shalloway (1992). "Application of the renormalization group to deterministic global minimization of molecular conformation energy functions." J. Global Optim.** https://scilit.com/publications/403bd7ae2e73c04b7a445ce565bbca1d [S]
Packet annealing tracks Gaussian probability packets over a scale-dependent effective potential, splitting packets as the scale is refined.
GPP: scale-dependent effective energy corresponds to coarse-grained (block) variables with effective couplings.

**3.6 Ma & Straub (1994). "Simulated annealing using the classical density distribution." J. Chem. Phys.** https://scilit.com/publications/a1b9c90be971b90ed7225a6852fa99b9 [S]
**Tsoo & Brooks (1994). "Cluster structure determination using Gaussian density distribution global minimization methods." J. Chem. Phys. 101, 6405.** https://scilit.com/publications/aabe6c5e73b2d50ad859226e9b3f7be7 [A]
Gaussian density annealing evolves floating Gaussians on a thermally averaged potential while cooling. Tsoo & Brooks caution that "the nature of the underlying free energy surface may diminish the efficacy of the GDA."
GPP: the discrete counterpart is mean-field annealing, with the same caveat that the free-energy minimum can follow the wrong basin.

**3.7 Moré & Wu (1997). "Global Continuation for Distance Geometry Problems." SIAM J. Optim.** https://epubs.siam.org/doi/10.1137/S1052623495283024 [S]
Gaussian-transform smoothing with continuation to zero; finds global minimisers of distance-geometry problems far more reliably than multistart.
GPP: clean numerical evidence that kernel continuation works when the objective is a sum of pair terms, as the cut is.

**3.8 Hart, Pappu & Ponder (2000). "Exploring the similarities between potential smoothing and simulated annealing." J. Comput. Chem.** https://profiles.wustl.edu/en/publications/exploring-the-similarities-between-potential-smoothing-and-simula/ [S]
Smoothing acts like thermal averaging: the smoothing level maps to a temperature. Pure smoothing fails when minima cross in energy order, so local search is needed during reversal.
GPP: warns that a smoothing parameter may only reparametrise T. In constant-T SA the two should be varied independently.

**3.9 Wenzel & Hamacher (1999). "Stochastic Tunneling Approach for Global Minimization of Complex Potential Energy Landscapes." PRL 82, 3003.** https://arxiv.org/abs/physics/9903008 [S]
Monte Carlo runs on f = 1 − exp(−γ(E − E_best)). Everything far above the best energy is flattened, so the walker crosses high barriers freely while the region near the best energy stays resolved.
GPP: a one-line change to constant-T SA, equivalent to an energy-dependent temperature.

**3.10 Hansmann & Wille (2002). "Global Optimization by Energy Landscape Paving." PRL 88, 068105.** https://arxiv.org/abs/physics/0201054 [A]
**Laio & Parrinello (2002). "Escaping free-energy minima." PNAS.** https://arxiv.org/abs/cond-mat/0208352 [S]
Low-temperature Monte Carlo on an energy raised by a function of the visit histogram (formula from memory: E + f(H(q,t))); the abstract describes it as combining surface deformation with tabu search. Metadynamics deposits Gaussians along chosen collective variables to fill wells.
GPP: histogram penalty on the cut value, on overlap with the best partition, or on the imbalance.

**3.11 Berg & Neuhaus (1992). "Multicanonical ensemble: a new approach to simulate first-order phase transitions." PRL.** https://arxiv.org/abs/hep-lat/9202004 [S]
**Wang & Landau (2001). "Efficient, multiple-range random walk algorithm to calculate the density of states." PRL.** https://arxiv.org/abs/cond-mat/0011174 [S]
Sampling with weights of about 1/g(E) makes the energy histogram flat, so the walker diffuses across barriers. Wang–Landau learns g(E) on the fly.
GPP: flatten along the imbalance coordinate in the Flip neighbourhood, so the walk passes freely through unbalanced states.

**3.12 Hukushima & Nemoto (1996). "Exchange Monte Carlo Method and Application to Spin Glass Simulations." J. Phys. Soc. Jpn.** https://arxiv.org/abs/cond-mat/9512035 [S]
Replicas at different temperatures exchange configurations with a Metropolis rule.
GPP: exchange across smoothness levels at one temperature, so every replica runs at fixed smoothness.

**3.13 Tsallis & Stariolo (1996). "Generalized simulated annealing." Physica A.** https://arxiv.org/abs/cond-mat/9501047 [S]
The Boltzmann acceptance factor is replaced by a power-law (q-exponential) form with fat tails.
GPP: at fixed parameters this is another energy-dependent temperature, comparable to 3.9.

**3.14 Möbius, Neklioudov, Díaz-Sánchez, Hoffmann, Fachat & Schreiber (1997). "Optimization by Thermal Cycling." PRL 79, 4297.** https://arxiv.org/abs/cond-mat/0502241 [A]
Cyclic Metropolis heating followed by a local-search quench, applied to an ensemble of samples; much more efficient than SA on TSP.
GPP: a kick-and-quench cycle whose amplitude is the smoothness; easy to add to constant-T SA.

---

## 4. Continuous non-convex optimisation and ML

**4.1 Blake & Zisserman (1987). Visual Reconstruction. MIT Press.** https://dspace.mit.edu/handle/1721.1/1704?show=full [S]
Graduated non-convexity: start from a convex surrogate of the energy and deform it in stages to the true non-convex one, following the minimum.
GPP: the generic template; the open question is what the convex end is for bisection (spectral or SDP).

**4.2 Mobahi & Fisher (2015). "A Theoretical Analysis of Optimization by Gaussian Continuation." AAAI.** https://ojs.aaai.org/index.php/AAAI/article/view/9356 [S]
Bounds the objective value reached by Gaussian homotopy in terms of a problem-dependent quantity; a companion paper links Gaussian smoothing to convex envelopes.
GPP: theory for why the smooth end should be near-convex, which motivates checking that large graph-kernel smoothing reduces to spectral bisection.

**4.3 Hazan, Levy & Shalev-Shwartz (2016). "On Graduated Optimization for Stochastic Non-Convex Problems." ICML.** https://proceedings.mlr.press/v48/hazanb16.html [S]
Defines a class of functions for which optimising successively less-smoothed versions, smoothed by sampling in a ball, provably reaches a near-global optimum.
GPP: "smoothing by sampling a neighbourhood" is exactly what is vacuous for the cut (finding 1), so the ball must be defined differently.

**4.4 Iwakiri, Wang, Ito & Takeda (2022). "Single Loop Gaussian Homotopy Method for Non-convex Optimization." NeurIPS.** https://proceedings.neurips.cc/paper_files/paper/2022/hash/2e622ac74f66df03b686a12e2e0e4424-Abstract.html [S]
Updates the variable and the smoothing level in one loop, without solving each level to convergence.
GPP: let the smoothing parameter perform its own random walk or descent alongside the configuration.

**4.5 Duchi, Bartlett & Wainwright (2012). "Randomized Smoothing for Stochastic Optimization." SIAM J. Optim.** https://arxiv.org/pdf/1103.4296 [S]
**Salimans et al. (2017). "Evolution Strategies as a Scalable Alternative to Reinforcement Learning." arXiv:1703.03864.** https://arxiv.org/abs/1703.03864v2 [S]
Both optimise the expectation of the objective under random perturbation of the argument, estimated by sampling.
GPP: for a quadratic pseudo-Boolean function this expectation is affine in the function itself (finding 1); useful as a negative control.

**4.6 Gulcehre, Moczulski, Visin & Bengio (2017). "Mollifying Networks." ICLR.** https://arxiv.org/pdf/1608.04980 [S]
Starts training on a heavily noise-smoothed, nearly linear objective and anneals the noise.
GPP: same template as 4.1.

**4.7 Keskar et al. (2017). "On Large-Batch Training for Deep Learning: Generalization Gap and Sharp Minima." ICLR.** https://arxiv.org/pdf/1609.04836 [S]
**Kleinberg, Li & Yuan (2018). "An Alternative View: When Does SGD Escape Local Minima?" ICML.** https://proceedings.mlr.press/v80/kleinberg18a.html [S]
**Hochreiter & Schmidhuber (1997). "Flat Minima." Neural Computation.** [unverified]
Noise in SGD drives it to wide minima. Kleinberg et al. formalise this: SGD effectively descends the loss convolved with its own gradient noise.
GPP: constant-T SA is already a smoother, so any added smoothing must be shown to do something T cannot.

**4.8 Baldassi, Borgs, Chayes, Ingrosso, Lucibello, Saglietti & Zecchina (2016). "Unreasonable effectiveness of learning neural networks: from accessible states and robust ensembles to basic algorithmic schemes." PNAS.** https://arxiv.org/pdf/1605.06444 [A]
The "robust ensemble" reweights configurations by a local free entropy, favouring dense regions of low-energy states. It is sampled by running y replicas with an attractive coupling γ. Replicated SA with y = 3 solved discrete perceptron instances in roughly N^1.7 iterations where plain SA scaled exponentially.
GPP: replicated SA or EO is a few lines on top of existing code; γ sets the smoothing scale.

**4.9 Chaudhari et al. (2017). "Entropy-SGD: Biasing Gradient Descent Into Wide Valleys." ICLR.** https://arxiv.org/pdf/1611.01838 [S]
**Chaudhari, Oberman, Osher, Soatto & Carlier (2018). "Deep relaxation: partial differential equations for optimizing deep neural networks."** https://arxiv.org/pdf/1704.04932 [S]
Entropy-SGD descends the local entropy, estimated by an inner Langevin loop tethered to the current point. The second paper shows local entropy solves a viscous Hamilton–Jacobi equation, so it is a PDE-smoothed loss.
GPP: tethered short SA runs around a "centre" partition give the discrete version.

**4.10 Baldassi & Zecchina (2018). "Efficiency of quantum vs. classical annealing in nonconvex learning problems." PNAS.** https://arxiv.org/abs/1706.08470v2 [S]
Quantum annealing of the binary perceptron finds wide flat minima and is exponentially faster than classical SA; the Trotter replicas play the role of the robust ensemble.
GPP: links 2.5 and 4.8; one replicated code covers both.

**4.11 Foret, Kleiner, Mobahi & Neyshabur (2021). "Sharpness-Aware Minimization for Efficiently Improving Generalization." ICLR.** https://arxiv.org/abs/2010.01412 [S]
Minimises the worst loss in a small neighbourhood, not the mean.
GPP: a max-over-neighbours cost (cut after the worst single adversarial flip) is nonlinear and so not vacuous, but it is expensive and I rank it low.

---

## 5. Clustering / assignment / layout

**5.1 Rose, Gurewitz & Fox (1990). "Statistical mechanics and phase transitions in clustering." PRL.** https://scilit.net/publications/f21685930b693036e514f377d6ee85a7 [S]
**Rose (1998). "Deterministic annealing for clustering, compression, classification, regression, and related optimization problems." Proc. IEEE.** https://www.ece.ucsb.edu/publications/rose/pubs/pub42-Proc11-98.pdf [S]
Clustering is cast as free-energy minimisation at temperature T. At high T there is one cluster; clusters split at critical temperatures set by the data covariance. Avoids many poor local minima but gives no global guarantee.
GPP: the first split is governed by a leading eigenvector, which is spectral bisection; T is a smoothness dial with a known critical value.

**5.2 Hofmann & Buhmann (1997). "Pairwise data clustering by deterministic annealing." IEEE TPAMI.** https://www.bohrium.com/paper-details/pairwise-data-clustering-by-deterministic-annealing/812458308928536576-2429 [S]
Deterministic annealing for clustering from a pairwise dissimilarity matrix, using mean-field approximations.
GPP: pairwise clustering with two equal-size clusters is graph bisection; this is the nearest clustering relative.

**5.3 Gold & Rangarajan (1996). "A graduated assignment algorithm for graph matching." IEEE TPAMI.** https://members.cbio.mines-paristech.fr/~jvert/svn/bibli/local/Gold1996graduated.pdf [S]
Permutation matrices are relaxed to doubly stochastic ones; softassign (exponentiate, then row/column normalise) enforces the constraints exactly at every step while a control parameter is raised.
GPP: softassign-style normalisation enforces balance on soft memberships with no penalty parameter.

**5.4 Kahng & Wang (2005). "Implementation and extensibility of an analytic placer" (APlace). IEEE TCAD.** https://vlsicad.ucsd.edu/Publications/Journals/j71.pdf (returned for this query; not opened) [S]
**Chen, Jiang, Hsu, Chen & Chang (2008). "NTUplace3." IEEE TCAD.** https://dblp.uni-trier.de/rec/journals/tcad/ChenJHCC08.html [S]
**Hsu, Chang & Balabanov (2011). "TSV-aware analytical placement for 3D IC designs." DAC.** https://typeset.io/pdf/tsv-aware-analytical-placement-for-3d-ic-designs-4ewirw35u6.pdf; patent https://patents.google.com/patent/US8689164 [S]
Non-smooth half-perimeter wirelength is replaced by log-sum-exp, or by the weighted-average model, with smoothing parameter γ. Bin density is smoothed with a bell-shaped function, and the density penalty weight is increased in stages.
GPP: wirelength corresponds to cut and density to balance. Two separate smoothness dials, one for the objective and one for the constraint, are standard practice there.

**5.5 Chan, Cong, Shinnerl, Sze & Xie (2006). "mPL6: enhanced multilevel mixed-size placement." ISPD.** https://researchr.org/publication/ChanCSSX06 [S]
Multilevel placement in which the density constraint is smoothed by solving a Helmholtz equation, with multiplier updates.
GPP: smoothing by an elliptic operator on a grid corresponds to (I + σL)^-1 on the vertex graph.

**5.6 Lu et al. (2015). "ePlace: Electrostatics-Based Placement Using Fast Fourier Transform and Nesterov's Method." ACM TODAES.** https://cseweb.ucsd.edu/classes/fa23/cse248-a/papers/placement/ePlaceACM.pdf [S]
**Cheng, Kahng, Kang & Wang (2019). "RePlAce." IEEE TCAD.** https://vlsicad.ucsd.edu/Publications/Journals/j126.pdf [S]
**Lin et al. (2019). "DREAMPlace." DAC.** https://www.doi.org/10.1145/3316781.3317803 [S]
Cells are charges; the density penalty is the electrostatic energy from a Poisson solve, which is globally smooth. The penalty weight starts small and grows, and the wirelength smoothing tightens as overflow falls. RePlAce makes the penalty locally adaptive; DREAMPlace runs it on GPU.
GPP: a ramped balance penalty together with a tightening objective smoother is the modern placement recipe; it argues for self-adjusting α in the Flip neighbourhood.

---

## 6. Other combinatorial problems, multilevel, evolutionary computation

**6.1 Walshaw (2004). "Multilevel Refinement for Combinatorial Optimisation Problems." Annals of OR 131, 325–372.** https://gala.gre.ac.uk/id/eprint/807/ [A]
Recursive coarsening builds a hierarchy of approximations; a solution is found at the coarsest level and refined at each level. Applied to partitioning, colouring and TSP, with "compelling evidence" of benefit, though the paper says it "cannot be considered as a panacea". The "smoothing/filtering" reading of the paper's explanation is from my memory, not the abstract.
GPP: coarsening level as a fixed smoothness dial; cite in passing, since this is your colleague's area.

**6.2 Houdayer & Martin (1999). "Renormalization for Discrete Optimization." PRL.** https://arxiv.org/abs/cond-mat/9901276 [S]
**Kawashima (1999). "Optimization Algorithms Based on Renormalization Group." Prog. Theor. Phys. Suppl.** https://arxiv.org/pdf/cond-mat/9911142 [A]
Variables that agree across a population of local optima are merged into block variables, and the reduced problem is solved recursively. Kawashima reviews real-space renormalisation heuristics and how block spins relate to low-energy excitations.
GPP: contract vertices whose pairwise relation is the same in all of several independent SA or EO runs, then run on the contracted graph.

**6.3 Zintchenko, Hastings & Troyer (2015). "From local to global ground states in Ising spin glasses." Phys. Rev. B.** https://www.arxiv.org/pdf/1408.1901 [A]
Groups of strongly coupled spins are optimised with the rest of the system frozen as an effective field, recursively. Reported as more efficient than SA on every benchmark, with better scaling.
GPP: optimise local patches against a frozen exterior, with a balance-neutral exchange; natural for geometric graphs.

**6.4 Klemm, Mehta & Stadler (2023). "Optimisation via encodings: a renormalisation group perspective." arXiv:2303.16258.** https://arxiv.org/abs/2303.16258 [A]
Cover-encoding maps transform a rugged landscape into one without local minima by mapping the search space onto smaller subspaces, a form of coarse-graining the authors relate to renormalisation.
GPP: an encoding of partitions, for example a vertex ordering plus a cut point, changes the landscape without changing the objective.

**6.5 Charon & Hudry (1993). "The noising method: a new method for combinatorial optimization." OR Letters.** https://researchportal.ip-paris.fr/en/publications/the-noising-method-a-new-method-for-combinatorial-optimization/ [S]
Local search runs on data, or on cost differences, with added random noise whose amplitude decreases to zero. It generalises threshold accepting and SA.
GPP: noise on cost differences redrawn every step is just a temperature; noise on edge weights that is held for a while is a different thing.

**6.6 Codenotti, Manzini, Margara & Resta (1996). "Perturbation: An Efficient Technique for the Solution of Very Large Instances of the Euclidean TSP." INFORMS J. Comput. 8(2).** https://pubsonline.informs.org/doi/fpi/10.1287/ijoc.8.2.125 [A]
Local optima are escaped by perturbing the instance, not the solution, then re-optimising and switching back. Reported to beat other iterated local search methods up to 100,000 cities.
GPP: perturb edges or weights, or jitter coordinates for geometric graphs, re-optimise, then restore.

**6.7 Storer, Wu & Vaccari (1992). "New Search Spaces for Sequencing Problems with Application to Job Shop Scheduling." Management Science.** https://pubsonline.informs.org/doi/fpi/10.1287/mnsc.38.10.1495 [S]
Search is carried out in "problem space" (perturbed data fed to a fast heuristic) or "heuristic space" (perturbed heuristic parameters).
GPP: search over edge-weight perturbations with a greedy bisection as decoder.

**6.8 Voudouris & Tsang (1999). "Guided local search and its application to the traveling salesman problem." EJOR.** https://ideas.repec.org/a/eee/ejores/v113y1999i2p469-499.html [S]
At each local minimum, penalties are added to solution features with the highest utility (cost divided by one plus current penalty), and search follows cost plus λ times penalties.
GPP: features are cut edges; with unit costs the utility rule penalises the least-penalised cut edges first.

**6.9 Schrimpf, Schneider, Stamm-Wilbrandt & Dueck (2000). "Record Breaking Optimization Results Using the Ruin and Recreate Principle." J. Comput. Phys.** https://epub.uni-regensburg.de/74317/ [S]
A large part of the solution is destroyed and rebuilt greedily, with a threshold acceptance rule.
GPP: unassign a connected patch and reinsert greedily under balance; patch size is the dial.

**6.10 Dueck & Scheuer (1990). "Threshold accepting." J. Comput. Phys.** https://portal.mardi4nfdi.de/wiki/Publication:919753 [S]
**Dueck (1993). "New optimization heuristics: the great deluge algorithm and the record-to-record travel." J. Comput. Phys.** https://portal.mardi4nfdi.de/wiki/Publication:1208846 [S]
Deterministic acceptance by a threshold on the cost increase, or by an absolute "water level" or distance from the record.
GPP: record-to-record travel at fixed deviation is a flat-bottomed landscape below the best cut plus D, a crude cousin of 3.9.

**6.11 Gendreau, Hertz & Laporte (1994). "A Tabu Search Heuristic for the Vehicle Routing Problem." Management Science.** https://pubsonline.informs.org/doi/fpi/10.1287/mnsc.40.10.1276 [S]
Infeasible solutions are allowed with penalty weights that adjust themselves according to recent feasibility history.
GPP: self-adjusting imbalance penalty in the Flip neighbourhood.

**6.12 Johnson, Aragon, McGeoch & Schevon (1991). "Optimization by simulated annealing: an experimental evaluation; Part II, graph coloring and number partitioning." Operations Research.** https://faculty.washington.edu/aragon/pubs/annealing-pt2.pdf [S]
**Galinier & Hao (1999). "Hybrid evolutionary algorithms for graph coloring." J. Comb. Optim.** https://ideas.repec.org/a/spr/jcomop/v3y1999i4d10.1023_a1009823419804.html [S]
The choice of formulation (penalty function, fixed colour count with conflicts, Kempe chains) changes the landscape more than the search algorithm does. Number partitioning is the case where no neighbourhood made SA work.
GPP: the choice between Flip with penalty and Swap is itself a landscape transformation and should be reported as one.

**6.13 Mladenović & Hansen (1997). "Variable neighborhood search." Computers & OR.** https://dblp.org/rec/journals/cor/MladenovicH97 [S]
**Lourenço, Martin & Stützle (2003). "Iterated Local Search." Handbook of Metaheuristics.** https://arxiv.org/abs/math/0102188 [S]
**Burke et al. (2013). "Hyper-heuristics: a survey of the state of the art." JORS.** https://www.cs.stir.ac.uk/~goc/papers/HHSurveyJORS2013.pdf [S]
Variable neighbourhood search uses the fact that a local optimum of one neighbourhood need not be one of another. Iterated local search walks on the set of local optima. Hyper-heuristics choose among move operators online.
GPP: mixing Flip and Swap moves with a tunable ratio changes the landscape with no change to the objective.

**6.14 Goldberg & Richardson (1987). "Genetic algorithms with sharing for multimodal function optimization." ICGA.** https://www.bibsonomy.org/bibtex/1470cf4313b284c649a3554acdc96935d [S]
Fitness is derated by the number of nearby individuals, so the effective landscape depends on where the population already is.
GPP: repulsive coupling between replicas, the opposite sign of 4.8, as a diversification control.

**6.15 Yang & Flockton (1995). "Evolutionary algorithms with a coarse-to-fine function smoothing." IEEE ICEC.** https://pure.royalholloway.ac.uk/en/publications/evolutionary-algorithms-with-a-coarse-to-fine-function-smoothing/ [S]
**Asselmeyer, Ebeling & Rosé (1995). "Smoothing representation of fitness landscapes — the genotype-phenotype map of evolution." arXiv:adap-org/9508002.** https://arxiv.org/abs/adap-org/9508002 [A]
Explicit smoothing of the fitness function inside an evolutionary algorithm, coarse to fine. The second paper shows that a genotype–phenotype map can itself smooth the landscape.
GPP: early evolutionary-computation precedents; the encoding point matches 6.4.

**6.16 Hansen & Kern (2004). "Evaluating the CMA Evolution Strategy on Multimodal Test Functions." PPSN.** https://www.doi.org/10.1007/978-3-540-30217-9_29 [S]
**Lunacek & Whitley (2006). "The dispersion metric and the CMA evolution strategy." GECCO.** https://gpbib.pmacs.upenn.edu/gecco2006/docs/p477.pdf [S]
Large populations let CMA-ES average over local ruggedness and follow global (funnel) structure. The dispersion metric detects when that structure is absent, and there CMA-ES fails.
GPP: measure dispersion of the best partitions (pairwise overlap) on random versus geometric graphs before expecting smoothing to help.

**6.17 Whitley, Hains & Howe (2009). "Tunneling between optima: partition crossover for the traveling salesman problem." GECCO.** https://unpaywall.org/10.1145%2F1569901.1570026 [S]
The union of two local optima is decomposed into independent components and the better piece is taken from each; the offspring is usually itself a local optimum.
GPP: the same component decomposition as 2.6, applied greedily; my inference is that the two can be one routine.

**6.18 Sutton, Howe & Whitley (2010). "Directed Plateau Search for MAX-k-SAT." SoCS.** https://ojs.aaai.org/index.php/SOCS/article/view/18168 [S; abstract page blocked]
From memory: equal-cost moves on a plateau are ranked by a surrogate derived from the Walsh decomposition, approximating the mean objective over a Hamming region.
GPP: for a purely quadratic objective that surrogate is uninformative (finding 1), so plateau moves need a graph-structured tie-breaker.

**6.19 Kirjner, Yim, Samusevich, Bracha, Jaakkola, Barzilay & Fiete (2024). "Improving Protein Optimization with Smoothed Fitness Landscapes." ICLR.** https://arxiv.org/abs/2307.00494v3 [A]
Fitness is treated as a signal on a graph and smoothed by Tikhonov regularisation; Gibbs sampling then runs on the smoothed landscape. State-of-the-art results on GFP and AAV benchmarks.
GPP: the most direct recent precedent for "smooth by a graph Laplacian, then run MCMC".

**6.20 Angel, Bubeck, Peres & Wei (2017). "Local max-cut in smoothed polynomial time." STOC.** https://arxiv.org/pdf/1610.04807 [S]
With randomly perturbed edge weights, single-flip local search for max-cut ends in polynomially many steps.
GPP: theory behind using small random edge weights to remove ties and plateaus.

Recalled but not confirmed [unverified]: Glover & Hao (2011), "The case for strategic oscillation," Ann. OR; Fisher (1981), "The Lagrangian relaxation method for solving integer programming problems," Management Science; Martin & Otto (1996), "Combining simulated annealing with local search heuristics," Ann. OR (large-step Markov chains, includes partitioning); Kosowsky & Yuille (1994), "The invisible hand algorithm," Neural Networks; Nesterov & Spokoiny (2017), "Random gradient-free minimization of convex functions"; Kondor & Lafferty (2002), "Diffusion kernels on graphs," ICML; Hamacher (2006), adaptive stochastic tunneling, Europhys. Lett.; Peterson & Söderberg (1989), Potts mean-field for partitioning; Ochoa & Veerapen (2018), funnels in TSP local-optima networks.

---

## Transferable ideas for GPP

Ranked by novelty for GPP × ease of a pilot in a code that already keeps per-vertex gains. Every entry is my inference unless a published claim is cited. Notation: s_i = ±1, A = adjacency, g_i = gain of moving i, M = Σ s_i, c = mean degree. Always record the true cut, whatever landscape the search runs on.

**1. Graph-kernel instance smoothing. Novelty high, ease high.**
- What: run unchanged SA or EO on a weighted graph W_σ = A + σ·A₂, where A₂ counts common neighbours. For geometric graphs, use a wider radius or a soft Euclidean kernel. Gains stay incremental at O(c²) per move.
- Why: this is the form of Gu–Huang or diffusion smoothing that is not vacuous for GPP (findings 1 and 2). I expect a long-range kernel to approach spectral bisection, giving a homotopy from spectral to true cut; this should be checked.
- Smoothness: σ, or the kernel radius.
- Fixed level: yes. It is a static, well-defined instance.
- EO: fully compatible (fitness is weighted good over weighted total).
- Sources: 3.3, 3.4, 3.7, 5.5, 5.6, 6.19, 1.9.

**2. Second-level tie-breaking (the σ → 0⁺ limit of idea 1). Novelty high for EO, ease very high.**
- What: in EO, rank by (fitness, mean fitness of neighbours). In SA, accept a ΔE = 0 move according to the sign of its two-hop gain.
- Why: plateaus dominate (1.11), and the Walsh surrogate of 6.18 is uninformative for quadratic objectives.
- Smoothness: none, or a sideways-move probability as in PAWS.
- Fixed level: yes.
- EO: natural; EO has many fitness ties.
- Sources: 1.9, 1.6, 6.18.

**3. Dynamic edge weights with scaling and probabilistic smoothing. Novelty medium–high, ease high.**
- What: w_e starts at 1. On a trigger, scale or increment the weights of cut edges; with probability P_s pull all weights toward their mean. Gains update in O(1) per changed edge.
- Trigger: stagnation for SA; a fixed interval or the "age" of an edge in the cut for EO, which never sits in a local minimum.
- Caution: at constant T, weight inflation is hidden cooling. Renormalise the mean weight to 1 or use the weight-conserving variant (1.8).
- Smoothness: ρ and P_s, with α.
- Fixed level: yes for the parameters (a stationary process). Frozen weights are not expected to help; this is a published claim (1.7), so run that ablation.
- EO: yes.
- Sources: 1.1–1.8, 6.8, 2.10.

**4. Entropic bias: bonus for free vertices. Novelty high, ease medium.**
- What: energy = cut − μ·(number of vertices with g_i = 0). The change per move needs only the neighbours' gains, O(degree).
- Smoothness: μ.
- Fixed level: yes. The published use is a fixed bias, and SA on the biased measure improved (1.15).
- EO: partial; use it as a tie-breaker or an additive fitness term.
- Sources: 1.15, 1.16.

**5. Stochastic tunneling for constant-T SA. Novelty medium, ease very high.**
- What: accept with exp(−β·Δf), f = 1 − exp(−γ(E − E_best)). This is an energy-dependent temperature.
- Caution: when E_best improves the walk can freeze; rescale β to hold the acceptance rate.
- Smoothness: γ.
- Fixed level: yes; the method is designed for fixed β and γ.
- EO: not directly. The analogue is making τ a function of E − E_best.
- Sources: 3.9, 3.13, 6.10.

**6. Replicated SA / replicated EO (robust ensemble). Novelty high, ease medium.**
- What: y = 3–7 partitions, each with an extra term −(γ/β)·s_i^a·(sum of the other replicas at i). Keep per-vertex replica sums for O(1) updates.
- Caution: GPP has a global sign symmetry; align replicas by anchoring one vertex or by the sign of the overlap.
- Smoothness: γ, and y.
- Fixed level: yes; fixed γ defines the ensemble at one distance scale. Increasing γ over time is optional.
- EO: yes; add κ·(agreement with the other replicas) to the fitness.
- Sources: 4.8–4.10, 1.16, 2.5.

**7. Exchange across smoothness levels at one temperature. Novelty high, ease medium.**
- What: a ladder of replicas over σ (idea 1), α (balance penalty) or γ (idea 5), all at the same T, with the standard exchange test.
- Smoothness: the ladder itself; each replica is at a fixed level.
- Fixed level: yes, by construction. It also avoids choosing a schedule.
- EO: no acceptance rule; use periodic copying of the configuration with the best true cut down the ladder (a heuristic, not detailed balance).
- Sources: 3.12, 4.4.

**8. Quenched instance perturbation. Novelty medium, ease very high.**
- What: every K sweeps redraw w_e = 1 + r·ξ_e, or drop edges with probability r, or jitter coordinates for geometric graphs.
- Smoothness: r, and K.
- Fixed level: yes with periodic redraws. Per-step redraws are only a temperature (6.5) and add nothing at constant T. A single frozen draw is still useful for removing ties (6.20).
- EO: yes; noise in fitness softens the ranking and interacts with τ.
- Sources: 6.5–6.7, 6.20.

**9. Flat histogram in the imbalance coordinate (Flip neighbourhood). Novelty medium–high, ease medium.**
- What: replace α·M² by a learned weight over M in [−W, W] at fixed T, or by a histogram penalty c·H(M).
- Smoothness: window W, or paving strength c.
- Fixed level: yes once the weights have converged (a production run with fixed weights).
- EO: weak; at most it biases which side is chosen.
- Sources: 3.10, 3.11.

**10. Vector-spin relaxation with an anisotropy dial. Novelty medium, ease medium–low.**
- What: unit vectors in 2 or 3 dimensions with energy Σ(1 − v_i·v_j)/2 − D·Σ(v_i·e₁)², balance by penalty on |Σv|². Round by sweeping a dividing plane, then repair and polish.
- Smoothness: D (0 is the smooth vector model, large D is Ising), and the dimension k.
- Fixed level: yes.
- EO: moderate; fitness v_i·h_i/|h_i|, and the worst spin is re-oriented.
- Sources: 2.3, 2.4, 2.15.

**11. Disagreement-cluster exchange between two runs. Novelty medium, ease medium.**
- What: find connected clusters where two aligned partitions differ and swap a cluster's assignment between them. The cut sum is conserved; fix balance by pairing clusters of opposite net sign.
- Expectation: it works only when the disagreement set does not percolate, so more likely on geometric and low-degree graphs late in a run.
- Smoothness: none; only the frequency of the move.
- Fixed level: yes.
- EO: yes.
- Sources: 2.6, 6.17.

**12. Temporal smoothing of fitness. Novelty medium, ease very high.**
- What: rank on an exponential moving average of each vertex's fitness, not the instantaneous value (lazy update with timestamps).
- Smoothness: averaging rate η.
- Fixed level: yes.
- EO: designed for EO. In SA it gives a non-reversible heat-bath-like rule.
- Sources: 2.11, 2.12, 2.8, 1.2.

**13. Value-based selection with offset, and break-only fitness. Novelty medium, ease very high.**
- What: choose vertex i with probability ∝ (ε + same-side neighbours of i)^(−c_b), not by rank power law. Integer buckets give O(1) sampling.
- Note: this smooths the selection rule, not the landscape; label it that way.
- Smoothness: ε (flattening offset) and c_b, which plays the role of τ.
- Fixed level: yes.
- EO: it is an EO variant.
- Source: 1.10.

**14. Basin-hopping transform at constant T. Novelty low–medium, ease high.**
- What: Metropolis on the cut after a greedy quench. For EO, quench a copy every K steps and record it.
- Smoothness: kick size.
- Fixed level: yes; this is how basin-hopping is run, and 3.1 explains why it works.
- EO: sampling only.
- Likely prior art for partitioning: Martin & Otto [unverified].

**15. Fixed coarsening level as the dial. Novelty low for GPP, ease medium.**
- What: long SA or EO runs on a graph contracted to blocks of size 2^ℓ, with blocks from matching or from consensus across runs (6.2).
- Smoothness: ℓ.
- Fixed level: yes.
- EO: yes, with weighted fitness.
- Sources: 6.1–6.3.

**16. Fixed-T mean-field or soft-spin preconditioner. Novelty low, ease medium.**
- What: iterate noisy mean-field updates at one temperature with a balance term, round, then hand to SA or EO.
- Expectation: just below the critical temperature the solution should be spectral-like (from linearising the mean-field equation).
- Smoothness: T, or pump/bifurcation parameter.
- Fixed level: yes.
- EO: weak; use as initial state or fitness prior.
- Prior art exists on GPP (2.2, 2.13). The error-variable control of 2.10 on GPP may be new.

**17. Self-adjusting balance penalty. Novelty low, ease very high.**
- What: in the Flip neighbourhood, multiply or divide α according to recent balance history, or ramp it.
- Smoothness: α.
- Fixed level: fixed α is the standard Johnson et al. setting, which your colleague covers.
- EO: a window on the allowed imbalance.
- Sources: 6.11, 5.6.

### Controls worth building into any pilot
- **Vacuity check:** confirm numerically that uniform-noise smoothing leaves move ranking unchanged (finding 1). This justifies ideas 1–4.
- **Temperature confound:** vary the smoothness and T independently (3.8, 4.7); a smoother that only reproduces a different T is not a result.
- **Frozen versus dynamic weights** for idea 3 (1.7).
- **Equal-CPU comparison** against plain greedy, SA and EO (2.14).
- **Wrong-basin risk:** smoothing can track to the wrong minimum (3.3, 3.6), so finish every smoothed run with a short unsmoothed polish.
