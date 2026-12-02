# Literature survey: the graph bipartitioning problem (GPP), with emphasis on landscape structure and smoothing

## Read this first: coverage and limits

- Both web budgets ran out mid-survey (search after about 60 queries, fetch after about 45 pages; both are shared limits). Categories 6 and 7 are thinner than I wanted, and several planned confirmations could not be run.
- Every "I found no paper doing X" below rests on one or two queries. Treat those as hypotheses to check, not established gaps.
- Verification tags on each entry:
  - **(read)**: I opened the abstract or PDF this session.
  - **(listing)**: title and URL appeared in search results; the summary is from my memory, not re-read.
  - **[unverified]**: recalled from memory; no URL seen this session.
- Formulas marked "my derivation" or "my inference" are mine, not statements from a paper.

---

## 1. Classic heuristics and benchmarks

**1.1 Kernighan & Lin (1970). "An efficient heuristic procedure for partitioning graphs." Bell Syst. Tech. J. 49:291–307.** (listing)
https://collaborate.princeton.edu/en/publications/an-efficient-heuristic-procedure-for-partitioning-graphs/
- Variable-depth pair exchange: each pass performs a greedy sequence of locked swaps, accepting negative gains, and keeps the best prefix.
- Relevance to smoothing for GPP: changes the landscape through the neighbourhood, not the cost. KL optima are the objects of all big-valley studies and the baseline on geometric graphs.

**1.2 Fiduccia & Mattheyses (1982). "A linear-time heuristic for improving network partitions." 19th DAC.** (listing)
https://researchr.org/publication/FiducciaM82
- Single-vertex moves with gain buckets and a balance tolerance; linear time per pass.
- Relevance: the deterministic counterpart of the Flip neighbourhood, with a hard imbalance window instead of a quadratic penalty. With a hard window the landscape is no longer elementary (see Gaps).

**1.3 Johnson, Aragon, McGeoch, Schevon (1989). "Optimization by simulated annealing: an experimental evaluation; Part I, graph partitioning." Oper. Res. 37(6):865–892.** (read)
https://pubsonline.informs.org/doi/fpi/10.1287/opre.37.6.865 ; https://faculty.washington.edu/aragon/pubs/annealing-pt1a.pdf
- Single-vertex moves over all partitions, cost = cut + α(|V1|−|V2|)², recommended α = 0.05. Large α gives poor results; very small α can freeze unbalanced.
- The penalty formulation is motivated by extra escape routes and a neighbourhood of n instead of n²/4.
- Test graphs: G(n,p) with n = 124–1000 and degree 2.5–20; geometric graphs with n = 500 or 1000 and degree 5–40.
- SA beats KL increasingly with n on random graphs. KL clearly beats SA on geometric graphs, attributed to local optima being far apart.
- Relevance: α is already a landscape-modification knob. The random-versus-geometric contrast is the key phenomenon any smoothing explanation must reproduce.

**1.4 Bui, Chaudhuri, Leighton, Sipser (1987). "Graph bisection algorithms with good average case behavior." Combinatorica 7:171–191.** (listing)
https://link.springer.com/article/10.1007/BF02579448
- Introduces d-regular graphs with planted bisection width b. A flow-based algorithm provably finds and certifies the optimum for almost all such graphs with small b.
- Relevance: source of the planted-bisection benchmark class used by Boese et al.; shows global methods succeed where 2-change local search fails.

**1.5 Bui, Heigham, Jones, Leighton (1989). "Improving the performance of the Kernighan-Lin and simulated annealing graph bisection algorithms." 26th DAC, 775–778.** (read, abstract)
https://pure.psu.edu/en/publications/improving-the-performance-of-the-kernighan-lin-and-simulated-anne/
- Both KL and SA improve as average degree rises. A compaction heuristic substantially improves both on graphs of average degree ≤ 4.
- From memory, compaction contracts a random maximal matching, bisects the denser half-size graph, then refines on the original.
- Relevance: the earliest "coarsen to make the landscape easier for SA" result, and a direct precursor of multilevel. It suggests a densification homotopy (see Gaps).

**1.6 Bui & Moon (1996). "Genetic algorithm and graph partitioning." IEEE Trans. Comput. 45(7):841–855.** (listing)
https://pure.psu.edu/en/publications/genetic-algorithm-and-graph-partitioning/
- Hybrid GA with a fast KL-type improvement and BFS-based gene reordering. Defines the widely reused benchmark set (Gn.d, Un.d, breg, cat/rcat, grid).
- Relevance: the benchmark family on which later landscape studies were made.

**1.7 Battiti & Bertossi (1999). "Greedy, prohibition, and reactive heuristics for graph partitioning." IEEE Trans. Comput. 48(4):361–385.** (listing)
https://researchr.org/publication/BattitiB99
- Min-Max greedy construction plus fixed and reactive tabu (prohibition) search; long the reference metaheuristic on the Bui–Moon set.
- Relevance: prohibition is a history-dependent landscape modification, an alternative to static smoothing.

**1.8 Rolland, Pirkul, Glover (1996). "Tabu search for graph partitioning." Ann. Oper. Res. 63:209–232.** [unverified]
- Tabu search with single-vertex moves and a dynamically oscillating imbalance tolerance (as I recall it).
- Relevance: an early relaxed-balance schedule; the closest classic analogue of annealing α.

**1.9 Martin & Otto (1996). "Combining simulated annealing with local search heuristics." Ann. Oper. Res. 63:57–75.** (read, tech-report version)
https://www.doi.org/10.1007/BF02601639 ; https://digitalcollections.ohsu.edu/record/3983/files/csetech-300.pdf
- Chained local optimisation: a Markov chain over KL optima with a cluster-swap kick grown from cut-edge seeds, plus a Metropolis test.
- Found the best cuts on geometric graphs and beat KL and SA on sparse random graphs of degree 5.
- Relevance: SA on the transformed landscape f(LS(x)), a nonlinear smoothing and so not blocked by the elementary-landscape property. The cluster kick is what geometric graphs need.

**1.10 Jerrum & Sorkin (1998). "The Metropolis algorithm for graph bisection." Discrete Appl. Math. 82:155–175.** (read, abstract)
https://researchonline.lse.ac.uk/id/eprint/35531
- Proves that fixed-temperature Metropolis finds the planted bisection of a random planted-bisection graph in about O(n^(2+ε)) steps for a range of density gaps. A modified neighbourhood gives about O(n^(1+ε)).
- Relevance: the main rigorous result for constant-temperature SA on GPP, exactly the student's SA variant. Shows the neighbourhood, not cooling, sets the exponent.

**1.11 Berry & Goldberg (1999). "Path optimization for graph partitioning problems" (arXiv title: "Path optimization and near-greedy analysis for graph partitioning: an empirical study").** (listing)
https://arxiv.org/pdf/math/9504213
- Generalises KL to sequences ("paths") of moves and studies near-greedy variants empirically.
- Relevance: another neighbourhood-enlargement route.

**1.12 Buluç, Meyerhenke, Safro, Sanders, Schulz (2016). "Recent advances in graph partitioning." Algorithm Engineering, LNCS 9220.** (read)
https://arxiv.org/pdf/1311.3144
- Covers KL/FM variants, tabu, diffusion, flow-based refinement, multilevel, evolutionary methods, spectral and SDP. Mentions SA only in passing and does not mention EO.
- Follow-up: Çatalyürek et al. (2023), "More recent advances in (hyper)graph partitioning," ACM Comput. Surv. (listing) https://arxiv.org/pdf/2205.13202
- Relevance: SA/EO-style physics heuristics sit outside the algorithm-engineering mainstream, so "why do they work" is under-studied there.

**1.13 Further items.** [unverified]
- Benlic & Hao (2011), multilevel tabu search, Comput. Oper. Res.
- Galinier, Boujbel, Fernandes (2011), memetic algorithm with tabu (existence corroborated by the survey above).
- Carson & Impagliazzo (2001), "Hill-climbing finds random planted bisections," SODA.
- Dimitriou & Impagliazzo (1998), "Go with the winners for graph bisection," SODA.
- Kim, Hwang, Kim, Moon (2011), "Genetic approaches for graph partitioning: a survey," GECCO; probably https://groups.csail.mit.edu/EVO-DesignOpt/gecco2011Proceedings/proceedings/p473.pdf (URL seen, not opened, identity not confirmed).

---

## 2. Extremal Optimization for GPP

**2.1 Boettcher & Percus (2000). "Nature's way of optimizing." Artif. Intell. 119:275–286.** (read, abstract)
https://arxiv.org/abs/cond-mat/9901351
- Introduces EO: repeatedly replace the worst components, with one parameter; demonstrated on GPP and TSP as competitive with SA.
- From memory, the GPP fitness is λ_i = g_i/(g_i+b_i) (same-side versus cut edges of vertex i).
- Relevance: EO never evaluates the total cost when choosing a move. It runs on a rank-based local-fitness picture, so cost-function smoothing affects it only through local fitnesses.

**2.2 Boettcher (1999). "Extremal optimization of graph partitioning at the percolation threshold." J. Phys. A 32:5201.** (read, abstract)
https://arxiv.org/abs/cond-mat/9901353
- At equal runtime, SA's relative error grows relative to EO for large sparse graphs near the percolation threshold.
- Relevance: EO's advantage is documented at very low degree. My inference: it is not established for the student's degree range of 5–80.

**2.3 Boettcher & Percus (2001). "Optimization with extremal dynamics." Phys. Rev. Lett. 86:5211.** (read, abstract)
https://arxiv.org/abs/cond-mat/0010337
- τ-EO: pick rank k with probability ∝ k^(−τ) and update unconditionally. Competitive especially near phase transitions; applied to 3-colouring and ±J spin glasses.
- Relevance: τ plays the role of temperature. There is no detailed balance, so free-energy-smoothing arguments made for SA do not transfer directly.

**2.4 Boettcher & Percus (2001). "Extremal optimization for graph partitioning." Phys. Rev. E 64:026114.** (read, abstract)
https://arxiv.org/abs/cond-mat/0104214 ; https://link.aps.org/doi/10.1103/PhysRevE.64.026114
- On random graphs accuracy is stable with size and the error decays roughly as t^(−0.4).
- On geometric graphs average runs are far from optimal with large run-to-run fluctuations; only best-of-runs match predictions.
- From memory: the optimal τ satisfies τ−1 ~ 1/ln n.
- Relevance: EO shares SA's geometric-graph weakness. That is the regime where instance-level smoothing or coarsening is most likely to help EO.

**2.5 Earlier and expository EO papers.** (listing)
- Boettcher & Percus (1999), "Extremal optimization: methods derived from co-evolution," GECCO. https://arxiv.org/pdf/math/9904056
- Boettcher (2000), "Extremal optimization: heuristics via co-evolutionary avalanches," Comput. Sci. Eng. https://arxiv.org/pdf/cond-mat/0006374
- Relevance: implementation details (heap ranking, swap-partner choice) that determine what "neighbourhood" EO effectively uses.

**2.6 Boettcher & Grigni (2002). "Jamming model for the extremal optimization heuristic." J. Phys. A 35:1109.** (read, abstract)
https://www.arxiv.org/abs/cond-mat/0110165
- An analytically tractable jamming model reproduces EO's behaviour on spin glasses on fixed-degree random graphs.
- Related: Boettcher (2009), "Evolutionary dynamics of extremal optimization" (listing) https://www.scitepress.org/Papers/2009/23141/23141.pdf
- Relevance: the only theory of why EO works; any smoothed-EO proposal should say how it shifts the ergodic edge.

**2.7 Boettcher & Percus (2004). "Extremal optimization at the phase transition of the three-coloring problem." Phys. Rev. E 69:066703.** (listing)
https://arxiv.org/abs/cond-mat/0402282
- EO used to probe a colouring phase transition and backbone.
- Relevance: methodology for using EO as a measuring instrument.

**2.8 Middleton (2004). "Improved extremal optimization for the Ising spin glass." Phys. Rev. E 69:055701(R).** (read, abstract)
https://arxiv.org/abs/cond-mat/0402295
- "Jaded" EO adaptively lowers the chance of re-flipping recently selected spins.
- Speed-up of about 10^4 on 16×16 samples and 10^2 on 8×8×8 samples, growing with size.
- Relevance: a history-dependent fitness modification. I found no application to GPP.

**2.9 Heilmann, Hoffmann, Salamon (2004). "Best possible probability distribution over extremal optimization ranks." Europhys. Lett. 66:305.** (listing)
https://epljournal.edpsciences.org/10.1209/epl/i2004-10011-3
- Companion: Hoffmann, Heilmann, Salamon (2004), "Fitness threshold accepting over extremal optimization ranks," Phys. Rev. E 70:046704. https://typeset.io/pdf/fitness-threshold-accepting-over-extremal-optimization-ranks-4ukdcwgdoj.pdf
- From memory: for a fixed step budget the optimal rank distribution is a rectangular threshold, not a power law.
- Relevance: a theoretical critique of τ-EO. Whether the threshold rule beats τ-EO on GPP is, as far as I saw, untested.

**2.10 Wang & Okabe (2003). "A comparison of extremal optimization with flat-histogram dynamics for finding spin-glass ground states." J. Phys. Soc. Jpn.** (listing)
https://arxiv.org/abs/cond-mat/0210075
- Head-to-head of EO against flat-histogram Monte Carlo on 2D and 3D ±J spin glasses. I did not re-check which wins where.
- Relevance: an independent benchmark of EO against an energy-landscape-flattening method.

**2.11 Boettcher (2005). "Extremal optimization for Sherrington-Kirkpatrick spin glasses." Eur. Phys. J. B 46:501.** (listing)
https://arxiv.org/pdf/cond-mat/0407130
- EO on the dense limit to which large-degree GPP maps.
- Relevance: reference for EO scaling at the dense end of the student's degree range.

**2.12 Boettcher (2019). "Analysis of the relation between quadratic unconstrained binary optimization and the spin-glass ground-state problem." Phys. Rev. Research 1:033142.** (read, abstract)
https://arxiv.org/abs/1906.10036v2
- Adapts EO to QUBO and shows popular QUBO benchmarks are dominated by large local fields.
- Proposes judging heuristics by asymptotic finite-size scaling.
- Relevance: an evaluation protocol (scaling of the energy density, not best-known tables) suited to the thesis.

**2.13 Generalised and hybrid EO.** [unverified in detail]
- De Sousa & Ramos, Generalized EO (GEO); related title seen: https://www.academia.edu/71206033/Generalized_Extremal_Optimization_for_Solving_Complex_Optimal_Design_Problems
- Population-based and SA-hybrid EO variants (Chen, Lu and co-workers).
- Boettcher & Frank, "Optimizing at the ergodic edge," Physica A 2006.
- Relevance: none that I know of targets GPP landscape structure.

---

## 3. Landscape analysis of GPP

**3.1 Grover (1992). "Local search and the local structure of NP-complete problems." Oper. Res. Lett. 12:235–243.** (listing; content corroborated via 3.4)
https://portal.mardi4nfdi.de/wiki/Publication:1200797
- GPP under Swap satisfies a wave equation: the neighbourhood average is f + (k/d)(f̄ − f). The same holds for TSP 2-opt, colouring, and weight partitioning.
- Hence every local minimum is at or below the mean.
- My derivation for an n-vertex bisection with m edges: k/d = 8(n−1)/n², with f̄ = mn/(2(n−1)).
- Relevance: the central constraint. Linear neighbourhood-averaging smoothings are affine maps of f (see Gaps).

**3.2 Stadler & Happel (1992). "Correlation structure of the landscape of the graph-bipartitioning problem." J. Phys. A 25:3103.** (read, one-line abstract)
https://www.tbi.univie.ac.at/papers/Abstracts/92-01-002abs.html ; https://scilit.com/publications/b369361592fb59ff47497633d78384ba
- Computes random-walk relaxation and autocorrelation for GBP. From memory, the Swap correlation length is ≈ (n−3)/8, consistent with my derivation in 3.1.
- Relevance: ruggedness in this sense depends only on n, not on the graph.

**3.3 Stadler (1996). "Landscapes and their correlation functions." J. Math. Chem. 20:1–45.** (listing)
https://www.doi.org/10.1007/BF01165154 ; https://www.tbi.univie.ac.at/papers/Abstracts/95-07-067abs.html
- Elementary landscapes are Laplacian eigenfunctions of the search graph, with exponential autocorrelation.
- Relevance: gives the general no-op theorem for diffusion smoothing on the search graph.

**3.4 Whitley, Sutton, Howe (2008). "Understanding elementary landscapes." GECCO, 585–592.** (read)
https://gpbib.cs.ucl.ac.uk/gecco2008/docs/p585.pdf
- Tutorial restatement of Grover's equation. Lists min-cut partitioning under vertex exchange as elementary and gives plateau and local-optimum corollaries.
- Related: Chicano, Whitley, Alba (2011), "A methodology to find the elementary landscape decomposition of combinatorial optimization problems," Evol. Comput. 19:597 (listing) https://riuma.uma.es/xmlui/handle/10630/8166?show=full
- Relevance: provides the tools to decide whether a modified cost (penalty, fields, weights) is still elementary.

**3.5 Angel & Zissimopoulos (1998). "Autocorrelation coefficient for the graph bipartitioning problem." Theor. Comput. Sci. 191:229–243.** (listing)
https://portal.mardi4nfdi.de/wiki/Publication:1127331
- Closed-form autocorrelation coefficient for GBP neighbourhoods, proposed as a predictor of local-search performance.
- Relevance: the predictor is instance-independent, so it cannot explain the random-versus-geometric difference (my inference).

**3.6 Krakhofer & Stadler (1996). "Local minima in the graph bipartitioning problem." Europhys. Lett. 34:85.** (read, abstract)
https://epljournal.edpsciences.org/10.1209/epl/i1996-00420-8 ; https://www.tbi.univie.ac.at/papers/Abstracts/96-01-02.html
- Numerical counts of local minima of GBP, interpreted via the correlation length.
- Relevance: a baseline count against which to measure whether a smoothing removes minima.

**3.7 Boese, Kahng, Muddu (1994). "A new adaptive multi-start technique for combinatorial global optimizations." Oper. Res. Lett. 16:101–113.** (read)
https://vlsicad.ucsd.edu/Publications/Journals/j15_a.pdf
- Reports a big-valley (cost–distance) correlation among bisection local minima on G(n,p) and planted regular graphs, less pronounced than for TSP. Some minima lie at maximal distance from the best.
- Relevance: motivates centre-seeking smoothings (local entropy, replicas), but the valley is weaker for bisection.

**3.8 Merz & Freisleben (2000). "Fitness landscapes, memetic algorithms, and greedy operators for graph bipartitioning." Evol. Comput. 8(1):61–91.** (read, abstract)
https://api.crossref.org/works/10.1162%2F106365600568103 ; PPSN 1998 precursor https://link.springer.com/doi/10.1007/BFb0056918 ; thesis https://dspace.ub.uni-siegen.de/handle/ubsi/181
- The landscape differs strongly by graph type. Epistasis is not the decisive factor; locality and regularity of the dependency graph are.
- Relevance: the structure that matters is in the instance graph, which is where smoothing should act.

**3.9 Kim & Moon (2003). "New usage of Sammon's mapping for genetic visualization." GECCO, LNCS 2723:1136–1147.** (read)
https://cs.york.ac.uk/rts/docs/GECCO_2003/papers/2723/27231136.pdf
- About 9,300 distinct KL optima of U500.10: cost versus mean distance to other optima correlates at 0.91, but there are several dense regions (multiple valleys).
- Related: Kim & Moon (2004), "Investigation of the fitness landscapes in graph bipartitioning: an empirical study," J. Heuristics. [unverified]
- Relevance: on geometric graphs the picture is several funnels, which is what basin-transition analysis should resolve.

**3.10 Schreiber & Martin (1999). "Cut size statistics of graph bisection heuristics." SIAM J. Optim. 10:231.** (read, abstract)
https://arxiv.org/abs/cond-mat/9804027 ; https://epubs.siam.org/doi/10.1137/S1052623497321523
- For local heuristics on sparse random graphs the cut size self-averages: Gaussian, with mean and variance ∝ N. This yields a quality-versus-speed ranking.
- Relevance: for large N restarts are useless; a smoothing helps only if it changes the heuristic's intensive energy density.

**3.11 Ochoa, Veerapen, Daolio, Tomassini (2017). "Understanding phase transitions with local optima networks: number partitioning as a case study." EvoCOP.** (read)
https://www.cs.stir.ac.uk/~goc/papers/understanding-phase-transitions-evocop2017.pdf
- Classic metrics (number of optima, basin sizes, barrier-tree features) barely change across the hardness transition.
- Funnel structure does change, and ILS success correlates with sink strength (R² ≈ 0.94).
- Relevance: the closest methodological template. It concerns number partitioning, and I found no local-optima-network study of graph bipartitioning.

**3.12 Barrier trees.** 
- Stadler & Flamm, "Barrier trees on poset-valued landscapes" (listing) https://www.tbi.univie.ac.at/papers/Abstracts/02-pfs-001.pdf
- Flamm, Hofacker, Stadler, Wolfinger (2002), "Barrier trees of degenerate landscapes." [unverified]
- Hallam & Prügel-Bennett (2005), "Large barrier trees for studying search." [unverified]
- Relevance: integer cut values give massive degeneracy, so plateau-aware barrier trees are needed. I found no barrier-tree study of GPP.

---

## 4. Statistical physics of graph bisection

**4.1 Fu & Anderson (1986). "Application of statistical mechanics to NP-complete problems in combinatorial optimisation." J. Phys. A 19:1605.** (listing)
https://ipgold.epfl.ch/_media/en/events/past_events/statphyssem/fu-anderson.pdf ; https://www.scilit.net/publications/cb9abd5ec096bfb54304de9d261e6bda
- Maps bisection of dense G(n,p) to the SK spin glass at zero magnetisation.
- From memory: cut ≈ pn²/4 − 0.38·n^(3/2)·sqrt(p(1−p)), with an ultrametric solution space.
- Relevance: at large degree the landscape is SK-like, a hierarchy of valleys at all scales with no single scale to smooth away.

**4.2 Early follow-ups.** (listing)
- Kanter & Sompolinsky (1987), "Graph optimisation problems and the Potts glass." https://cris.huji.ac.il/en/publications/graph-optimisation-problems-and-the-potts-glass/
- Banavar, Sherrington, Sourlas (1987), "Graph bipartitioning and statistical mechanics." https://scilit.com/publications/57f9eb72ab749ef103acd02d52749161
- Wong & Sherrington (1987), "Graph bipartitioning and spin glasses on a random network of fixed finite valence." https://researchportal.hkust.edu.hk/en/publications/graph-bipartitioning-and-spin-glasses-on-a-random-network-of-fixe/
- These extend the mapping to k-partitioning and finite connectivity, with SA numerics.
- Relevance: an early check of SA against theory on the student's graph class.

**4.3 Liao (1987). "Graph bipartitioning problem." Phys. Rev. Lett. 59:1625; and Liao (1988), "Replica-symmetric solution of the graph-bipartitioning problem."** (listing)
https://link.aps.org/doi/10.1103/PhysRevLett.59.1625 ; https://scilit.com/publications/a359aba3c1219790372f6314c6673297
- Replica-symmetric treatment of sparse random-graph bisection.
- Relevance: predicts a simple (single-cluster) solution space at low degree.

**4.4 Percus, Istrate, Gonçalves, Sumi, Boettcher (2008). "The peculiar phase structure of random graph bisection." J. Math. Phys. 49:125219.** (read)
https://arxiv.org/pdf/0808.1549
- For ER graphs the cut is zero below mean degree 2 ln 2 and extensive above.
- The authors argue solutions form a single cluster up to some higher α_d, because optimal cuts avoid the expander core and live in tree-like decorations. Replica symmetry breaking would set in only above that, which is unusual.
- Relevance: at mean degree ≥ 5 the student is in the presumably glassy phase, though the paper does not locate α_d.

**4.5 Zdeborová & Boettcher (2010). "A conjecture on the maximum cut and bisection width in random regular graphs." J. Stat. Mech. P02020.** (read)
https://arxiv.org/pdf/0912.4861
- Conjecture: max-cut = |E| − bisection width + o(·) on random regular graphs. Gives one-step-RSB energies for degrees 3–10.
- Numerics use τ-EO with τ = 1.2–1.3 and up to about 0.1·N³ updates.
- Relevance: bisection on random regular graphs is as frustrated as an antiferromagnet. Also documents how costly EO is when used as a ground-state oracle.

**4.6 Šulc & Zdeborová (2010). "Belief propagation for graph partitioning." J. Phys. A 43:285003.** (read, abstract)
https://arxiv.org/abs/0912.3563
- Enforces fixed magnetisation locally within belief propagation; yields the phase diagram and a heuristic solver.
- Relevance: belief propagation is a deterministic smoothed solver, an alternative baseline to mean-field annealing.

**4.7 Dembo, Montanari, Sen (2017). "Extremal cuts of sparse random graphs." Ann. Probab. 45:1190.** (read)
https://www.arxiv.org/pdf/1503.03923 ; https://www.doi.org/10.1214/15-AOP1084
- For G(n, γn): min-bisection/n = γ/2 − P*·sqrt(γ/2) + o(sqrt γ), with P* ≈ 0.7632. Analogous formula for regular graphs.
- In terms of mean degree c this is c/4 − P*·sqrt(c)/2 (my rewriting).
- Relevance: a rigorous yardstick for the student's G(n,p) runs at degrees 20–80.

**4.8 El Alaoui, Montanari, Sellke (2021/2023). "Local algorithms for maximum cut and minimum bisection on locally treelike regular graphs of large degree."** (read, abstract)
https://arxiv.org/abs/2111.06813
- A message-passing algorithm running in O(nkL) time achieves the Parisi value up to vanishing errors.
- Relevance: at large degree, near-optimal bisections are reachable in polynomial time. My inference: there is no topological barrier that smoothing must remove there; the question is only speed and constants.

**4.9 Further pointers.** (listing, not opened)
- Coja-Oghlan et al., "The Ising antiferromagnet and max cut on random regular graphs." https://arxiv.org/pdf/2009.10483
- "RSB bounds on the maximum cut" (2025). https://arxiv.org/pdf/2506.21296
- "Fixed-magnetization Ising on random graphs up to reconstruction" (2025). https://arxiv.org/pdf/2511.16620
- Martin, Monasson, Zecchina (2001), review. https://arxiv.org/pdf/cond-mat/0104428
- Reichardt & Bornholdt, "Partitioning and modularity of graphs with arbitrary degree distribution." https://arxiv.org/pdf/cond-mat/0606295
- [unverified]: Mézard & Parisi (1987), Europhys. Lett. 3:1067; Goldschmidt & De Dominicis (1990), Phys. Rev. B 41:2184; Gamarnik (2021), overlap gap property, PNAS.

---

## 5. Multilevel, spectral, flow and continuous relaxations

**5.1 Hendrickson & Leland (1995). "A multilevel algorithm for partitioning graphs." Supercomputing '95.** (listing)
https://www.springerprofessional.de/doi/10.1145/224170.224228
- Related: Karypis & Kumar (1998), "A fast and high quality multilevel scheme for partitioning irregular graphs," SIAM J. Sci. Comput. 20:359 (listing) https://www.cs.albany.edu/~jhh/courses/readings/karypis.siam98.metis.pdf
- Coarsen by matching, partition the coarsest graph, uncoarsen with KL/FM refinement (Chaco, METIS).
- Relevance: the dominant practical form of landscape transformation for GPP.

**5.2 Walshaw & Cross (2007). "JOSTLE: parallel multilevel graph-partitioning software – an overview."** (read)
https://core.ac.uk/download/67503.pdf
- Section "Multilevel landscapes": coarsening acts to "filter the solution space by placing restrictions on which solutions the refinement algorithm can visit" and can "gradually smooth the objective function".
- Evidence is sampled average cost per level. It does not claim that minima are removed.
- Relevance: the explicit multilevel-as-smoothing statement the student asked about. It is backed by sampling, not by basin or barrier analysis.

**5.3 Walshaw (2004). "Multilevel refinement for combinatorial optimisation problems." Ann. Oper. Res. 131:325–372.** (read, abstract)
https://ideas.repec.org/a/spr/annopr/v131y2004i1p325-37210.1023-banor.0000039525.80601.15.html
- Argues multilevel is a general metaheuristic (partitioning, colouring, TSP), "not a universal solution", with guidelines and a possible explanation.
- Relevance: a framework for wrapping SA or EO in a multilevel scheme.

**5.4 Sanders & Schulz (2011, 2013). "Engineering multilevel graph partitioning algorithms" (ESA) and "Think locally, act globally: highly balanced graph partitioning" (SEA); KaHIP.** (listing; content corroborated by the survey in 1.12)
https://arxiv.org/pdf/1012.0006 ; https://ar5iv.labs.arxiv.org/html/1210.0477
- Flow-based refinement around the boundary, localised FM, V/F-cycles, negative-cycle balancing.
- Related: Safro, Sanders, Schulz, "Advanced coarsening schemes for graph partitioning" https://arxiv.org/pdf/1201.6488
- Relevance: the strongest modern baselines; flow refinement is a non-local move.

**5.5 Soper, Walshaw, Cross (2004). "A combined evolutionary search and multilevel optimisation approach to graph-partitioning." J. Global Optim. 29:225–241.** (read: abstract plus the description in the survey 1.12)
https://gala.gre.ac.uk/id/eprint/815/ ; https://link.springer.com/article/10.1023/B:JOGO.0000042115.44455.f3
- Crossover and mutation perturb edge weights, with biases derived from parent partitions, then run the JOSTLE multilevel partitioner on the modified graph.
- Related: Sanders & Schulz (2012), "Distributed evolutionary graph partitioning" (never contract edges cut in a parent) https://arxiv.org/pdf/1110.0477
- Relevance: the clearest verified example of deliberate edge-weight modification as a search operator for GPP.

**5.6 Meyerhenke, Monien, Sauerwald (2009). "A new diffusion-based multilevel algorithm for computing graph partitions." J. Parallel Distrib. Comput. 69:750.** (listing; corroborated by the survey)
https://dblp.dagstuhl.de/rec/journals/jpdc/MeyerhenkeMS09.html
- Diffusion-based similarity inside the Bubble framework yields well-shaped partitions.
- Relevance: diffusion is used on the instance graph as a partitioner, not as a homotopy of the cost for SA/EO.

**5.7 Spectral and SDP.**
- Frieze & Jerrum (1997), "Improved approximation algorithms for MAX k-CUT and MAX BISECTION," Algorithmica 18:67 (listing) https://link.springer.com/doi/10.1007/BF02523688
- Burer, Monteiro, Zhang (2002), "Rank-two relaxation heuristics for MAX-CUT and other binary quadratic programs," SIAM J. Optim. 12:503 (listing) https://epubs.siam.org/doi/10.1137/S1052623400382467
- Hager, Phan, Zhang, "An exact algorithm for graph partitioning" (listing) https://arxiv.org/pdf/0912.1664
- Fiedler-vector spectral bisection and multilevel spectral (Barnard & Simon) are cited by the survey. [unverified]: Pothen, Simon, Liou (1990); Karisch, Rendl, Clausen (2000); Feige & Krauthgamer (2002).
- Relevance: low-rank relaxations are smoothings by lifting. The rank-two angle parametrisation is a cheap continuous landscape whose minima can seed SA/EO.

**5.8 Mean-field annealing for bisection.**
- Peterson & Anderson (1988), "Neural networks and NP-complete optimization problems; a performance study on the graph bisection problem," Complex Systems 2(1) (read, abstract) https://www.complex-systems.com/abstracts/v02_i01_a05
- Bilbro et al. (1988), "Optimization by mean field annealing," NIPS 1 (read, abstract) https://papers.nips.cc/paper/1988/hash/ec5decca5ed3d6b8079e2e7e7bacc9f2-Abstract.html
- Van den Bout & Miller (1990), "Graph partitioning using annealed neural networks," IEEE Trans. Neural Netw. 1:192 (listing) https://www.bohrium.com/paper-details/graph-partitioning-using-annealed-neural-networks/812461712090333185-13751
- Mean-field equations annealed in T on random and geometric graphs of 20–2000 vertices; competitive quality, and equilibrium reached 1–2 orders of magnitude faster than stochastic SA. Bilbro et al. identify critical temperatures.
- Relevance: a deterministic homotopy from a convex free energy to the discrete cost, on exactly the student's cost function. It is the oldest smoothing result for GPP.

---

## 6. Smoothing, homotopy and cost-modification ideas

**6.1 Gu & Huang (1994). "Efficient local search with search space smoothing: a case study of the traveling salesman problem (TSP)." IEEE Trans. SMC 24:728.** (listing)
https://dblp.uni-trier.de/rec/journals/tsmc/GuH94.html
- Shrink all distances toward their mean with an exponent schedule and track the optimum back to the original instance.
- Relevance: for GPP this transform is trivial (Swap) or equivalent to changing α (Flip); see Gaps.

**6.2 Schneider et al. (1997). "Search-space smoothing for combinatorial optimization problems." Physica A 243:77–112.** (read, abstract)
https://econpapers.repec.org/RePEc:eee:phsmap:v:243:y:1997:i:1:p:77-112
- Presents smoothing as a third strategy beside bigger moves and temperature-like control. Keywords indicate TSP.
- Relevance: the conceptual reference. I saw no sign that it treats partitioning.

**6.3 Charon & Hudry (1993, 2006). "The noising method: a new method for combinatorial optimization" (Oper. Res. Lett. 14:133) and "Noising methods for a clique partitioning problem" (Discrete Appl. Math. 154:754–769).** (2006 abstract read; 1993 listing)
https://researchportal.ip-paris.fr/en/publications/the-noising-method-a-new-method-for-combinatorial-optimization/ ; https://researchportal.ip-paris.fr/en/publications/noising-methods-for-a-clique-partitioning-problem/
- Decreasing random perturbation of the data or of cost differences. The 2006 paper adds "forgotten vertices" and "forgotten edges" schemes and a self-tuning variant.
- Relevance: applied to clique partitioning, not balanced bisection. I found no noising study on GPP with SA/EO.

**6.4 Chen, Guo, Vlatakis-Gkaragkounis, Yannakakis (2023). "Smoothed complexity of SWAP in local graph partitioning." arXiv.** (read)
https://arxiv.org/pdf/2305.15804
- With independently perturbed edge weights, any Swap local search terminates within φ·n^(O(log^10 n)) steps; same for 2-FLIP. KL remains PLS-complete in the worst case.
- Related listings: https://arxiv.org/pdf/1911.10381 ; https://arxiv.org/pdf/2211.07547
- Relevance: "smoothed" here means random instance perturbation. It shows weight noise destroys long improving sequences and plateau degeneracy, a rigorous handle on noising.

**6.5 Baldassi et al. (2016). "Unreasonable effectiveness of learning neural networks: from accessible states and robust ensembles to basic algorithmic schemes." PNAS.** (read)
https://arxiv.org/pdf/1605.06444
- Local-entropy objective realised by y coupled replicas. Replicated SA with scoping finds solutions in polynomial time where plain SA scales exponentially (perceptron); also tried on K-SAT.
- The authors state the scheme applies to other optimisation problems.
- Relevance: a nonlinear smoothing that is not blocked by the elementary property. I found no application to bisection.

**6.6 Shi et al. (2019). "Homotopic convex transformation: a new landscape smoothing method for the traveling salesman problem."** (listing)
https://arxiv.org/pdf/1906.03223
- Related: EB-GLS, guided local search using big-valley information (listing) https://arxiv.org/pdf/1709.07576
- Convex combination of the instance with a surrogate built around a known good solution; penalty-augmented costs.
- Relevance: both are TSP-only as far as I saw, and both are transferable templates.

**6.7 Sun, Guha, Dai (2022). "Annealed training for combinatorial optimization on graphs."** (read, abstract)
https://arxiv.org/abs/2207.11542
- Unsupervised neural solver with penalties chosen to keep the energy landscape smooth, plus an annealed loss to avoid poor optima near initialisation.
- Relevance: a modern restatement of mean-field annealing. I could not confirm that balanced partitioning is among its four tasks.

**6.8 Already-listed items that are landscape modifications of GPP.**
- 1.3: the α penalty.
- 1.5: compaction.
- 1.8: oscillating imbalance.
- 1.9: SA over KL optima.
- 5.2: multilevel filtering.
- 5.5: edge-weight bias.
- 5.6: diffusion.
- 5.8: mean-field annealing.
- [unverified]: Krishnamurthy (1984) look-ahead gains; Dutt & Deng (1996) probabilistic gains (PROP); Gold & Rangarajan (1996) graduated assignment.

---

## 7. Recent work (2018–2026)

**7.1 Nazi, Hang, Goldie, Ravi, Mirhoseini (2019). "GAP: Generalizable approximate graph partitioning framework."** (read, abstract)
https://arxiv.org/abs/1903.00614
- A GNN trained on a differentiable relaxed cut-plus-balance loss; generalises to unseen graphs and is up to 100× faster than the baseline.
- Relevance: a learned continuous relaxation; no landscape analysis.

**7.2 Gatti, Hu, Smidt, Ng, Ghysels (2022). "Graph partitioning and sparse matrix ordering using reinforcement learning and graph neural networks." JMLR 23(303).** (read, abstract)
https://www.jmlr.org/papers/v23/21-0644.html
- Actor-critic agent with SAGE layers refining partitions within a multilevel scheme; quality comparable to METIS and SCOTCH.
- Relevance: a learned refinement step inside coarsening.

**7.3 Schuetz, Brubaker, Katzgraber (2022). "Combinatorial optimization with physics-inspired graph neural networks." Nat. Mach. Intell. 4:367.** (listing)
https://arxiv.org/abs/2107.01188
- Critique: Boettcher (2023), "Inability of a graph neural network heuristic to outperform greedy algorithms…" (read, abstract) https://arxiv.org/abs/2210.00623v1
- Critique: Angelini & Ricci-Tersenghi (2023) (listing) https://arxiv.org/abs/2206.13211v2 ; authors' reply https://arxiv.org/abs/2303.12096
- Related: Boettcher (2023), "Deep reinforced learning heuristic tested on spin-glass ground states: the larger picture" (listing) https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10502061/
- The relaxed-QUBO GNN is only slightly better than gradient descent and is beaten by simple greedy on Max-Cut.
- Relevance: a cautionary benchmark standard. Compare smoothed variants against greedy and EO at scale, not only against each other.

**7.4 Yao, Bandeira, Villar (2019). "Experimental performance of graph neural networks on random instances of max-cut."** (listing)
https://arxiv.org/pdf/1908.05767
- Related: Kawamoto, Tsubaki, Obuchi (2018), "Mean-field theory of graph neural networks in graph partitioning" (listing) https://arxiv.org/pdf/1810.11908
- From memory: the GNN is about SDP-level on random regular graphs and EO is better.
- Relevance: one of the few recent papers using EO as the strong baseline on sparse random graphs.

**7.5 Zeng et al. (2024). "Performance of quantum annealing inspired algorithms for combinatorial optimization problems." Commun. Phys. 7:249.** (read)
https://link.springer.com/article/10.1038/s42005-024-01705-7
- Simulated bifurcation and coherent-Ising-machine variants on Max-Cut up to 20,000 nodes; no balance constraint.
- Related: Li et al. (2024), "Community detection by simulated bifurcation" (modularity, not bisection) (read) https://arxiv.org/abs/2501.00075v1
- Relevance: I found no verified simulated-bifurcation study of min-bisection with a balance penalty.

**7.6 Ushijima-Mwesigwa, Negre, Mniszewski (2017). "Graph partitioning using quantum annealing on the D-Wave system."** (listing)
https://arxiv.org/abs/1705.03082
- Related: "Multilevel combinatorial optimization across quantum architectures" https://arxiv.org/pdf/1910.09985 ; "Reducing quantum annealing biases for solving the graph partitioning problem" https://arxiv.org/pdf/2103.04963
- The QUBO for GPP is exactly Johnson's cost (cut plus a penalty times imbalance squared), with attention to the penalty weight.
- Relevance: the Ising-machine community is re-encountering the α-tuning problem.

**7.7 Recent pointers.** (listing, not opened)
- "Restoring sparsity in Potts machines via mean-field constraints" (2026). https://arxiv.org/pdf/2602.04200
- "Graph neural networks are heuristics" (2026). https://arxiv.org/pdf/2601.13465
- "Annealing machine-assisted learning of graph neural network for combinatorial optimization" (2025). https://arxiv.org/pdf/2501.05845
- [unverified]: Lucas (2014), "Ising formulations of many NP problems"; Goto et al. (2019, 2021), simulated bifurcation; Barrett et al. (2020), ECO-DQN; Ichikawa (2024), annealed penalty for continuous relaxation.

**7.8 New SA-versus-EO results on sparse graphs.**
- I found nothing beyond 2.12 and 7.3–7.4. A systematic SA-versus-EO scaling study at degrees 5–80 appears to be missing; one query only.

---

## Gaps and opportunities

1. **Search-graph diffusion is provably a no-op for Swap (my inference from 3.1 and 3.3).** Any linear neighbourhood-averaging operator maps the cut to a·f + b with a > 0. Ordering, local optima, basins and SA dynamics (up to a temperature rescale) are unchanged.

2. **The same holds for Flip with a quadratic penalty (my derivation).**
   - With spins s_i = ±1, f = (m/2 + αn) + Σ_{i<j} (2α − A_ij/2)·s_i·s_j, a pure order-2 function.
   - The average over the n flip neighbours is f̄ + (1 − 4/n)(f − f̄); correlation length ≈ n/4 flips.
   - This is independent of α, of the edge weights and of the graph type. In Hamming distance it equals the Swap value.

3. **Autocorrelation cannot explain Johnson et al.'s random-versus-geometric contrast (my inference from point 2 and 1.3).** It also cannot detect the effect of α or of coarsening. Basin, barrier or funnel analysis is required, which supports the thesis design.

4. **Gu–Huang smoothing collapses for unweighted GPP (my derivation).** Shrinking all weights toward the density p gives λ·cut + (1−λ)·p·|V1||V2|.
   - On balanced bisections this is affine in the cut.
   - For Flip it equals the original cost with α replaced by (α − (1−λ)p/4)/λ.
   - So uniform weight smoothing is nothing more than lowering the penalty coefficient. Useful instance smoothing must be non-uniform.

5. **α-annealing or α-tempering seems unstudied for SA/EO on GPP.** Johnson et al. used a fixed α = 0.05 and reported sensitivity. Rolland et al. oscillate a tolerance [unverified]. I found no systematic α schedule, no replica exchange in α, and no joint (T, α) study with constant-temperature SA.

6. **Non-quadratic or hard-window imbalance penalties break the elementary property.** With |imbalance| or an FM-style window, linear smoothing would no longer be trivial. Comparing basin structure for quadratic, absolute and windowed penalties is a cheap experiment I did not find in the literature.

7. **Instance-graph diffusion homotopy (my proposal; not found in the search).** Replace A by K_t = exp(−tL) in the cut.
   - As t → ∞ the objective is dominated by the Fiedler vector, so the optimum is spectral bisection.
   - As t → 0 it tends to the original cut.
   - Expect a benefit on geometric graphs and little on G(n,p), where the Fiedler vector is uninformative. A cheaper variant uses A + εA².

8. **Field homotopy from spectral bisection (my proposal).** Use f_λ = cut − λ·Σ v_i·s_i with v the Fiedler vector. The linear term has a different Laplacian eigenvalue (4/n versus 8(n−1)/n² under Swap, my derivation), so f_λ is genuinely non-elementary. Flip and swap gains stay O(degree).

9. **Densification instead of sparsification.** Bui et al. (1.5) found KL and SA improve with degree and that compaction helps at degree ≤ 4. The natural homotopy starts from a denser or coarser surrogate, the opposite of "forgotten edges" noising. A local-optima-network or barrier analysis per coarsening level would test Walshaw's smoothing claim (5.2), which rests on sampled mean costs only.

10. **Nonlinear smoothings are the ones not ruled out.** Examples: f(LS(x)) as in Martin & Otto (1.9), neighbourhood soft-min, local entropy and replicated SA (6.5).
    - Replicated constant-temperature SA on GPP appears untried.
    - It needs the overlap taken modulo the global side-swap symmetry.
    - The big-valley evidence is mixed: weaker than TSP (3.7), multi-funnel on geometric graphs (3.9).

11. **Smoothing for EO must act on local fitness, not total cost.** Jaded EO (2.8) and the threshold rank rule (2.9) were shown on spin glasses; I found no GPP tests. A graph-diffused or multilevel fitness that promotes cluster moves targets EO's documented weakness on geometric graphs (2.4). This is my suggestion.

12. **Stat-physics constraints on what smoothing can achieve on G(n,p).**
    - Use c/4 − 0.7632·sqrt(c)/2 per vertex (4.7) as the yardstick at large mean degree c.
    - Self-averaging (3.10) means a method helps only if it lowers the intensive energy density.
    - The large-degree landscape is SK-like and near-optimal bisections are reachable in polynomial time (4.8). My inference: smoothing may change rates on random graphs, but there is no geometric structure for coarsening to exploit.

13. **Mean-field annealing is the oldest smoothing for GPP and is competitive (5.8), but has never been analysed as a landscape.** Tracking the bifurcation tree of mean-field minima as T falls, on random versus geometric graphs, would be a continuous counterpart of barrier trees. The first bifurcation should be the spectral mode (my inference).

14. **Degeneracy must be handled explicitly in basin analysis.** Integer cuts give large plateaus. Either use plateau-aware definitions (3.12) or add small continuous weight noise, which the smoothed-analysis result (6.4) shows removes long improving sequences. Noising for balanced GPP with SA/EO appears untried.

15. **Edge-weight learning is under-explored for GPP.** The only verified deliberate edge-weight modification is Soper–Walshaw–Cross (5.5), used as crossover. Guided-local-search-style penalties on frequently cut edges, driving SA or EO, were not found in my (limited) search.