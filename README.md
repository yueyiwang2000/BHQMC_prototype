Here are some explanations for the bold_solver project.


what you need:
bold_ctqmc.py: the main program.
Markov_Chains.py: the Markov chain part.
NCAOCA.py: the NCA and OCA part.
svd_lib.py: the SVD part.
MC_lib_essential.py: a library for other functions.
bold_Example: result from your bold solver for reading input and comparing results.






input
this code will read the deltat.inp and PPG.0 from the prefix_in.
Currently it is 'bold_example', which is a 6th order calculation, but terminated after 1st iteration. This is what I used to check the result.
for the settings in the data of 'bold_example' see launch_bold_oneshot.py

output:
the output is saved in the prefix_out. It will create a folder called 'logs_YYYYMMDD_HHMMSS' and save the output there.
Y= year, M= month, D= day, H= hour, M= minute, S= second. YYYYMMDD_HHMMSS is the time when the program starts.







my notations:
diag: the diagram. in each pair of numbers in the diag, smaller number comes first.
e.g. diag=[0,1] but not [1,0].

dirspin: combined index of spin and direction of hybridization.
e.g. diag=[0,1]
dirspin=0 means spin up, hybridization 0 -> 1.
dirspin=1 means spin up, hybridization 0 <- 1.
dirspin=2 means spin down, hybridization 0 -> 1.
dirspin=3 means spin down, hybridization 0 <- 1.

PPs is the allowed pseudoparticle configurations given the diag and dirspin.
Once the diag and dirspin are determined, there are 3 possibilities:
1. PPs=0: this state is invalid because of pauli exclusion principle.
2. PPs=1: this state has a single pseudoparticle state.
3. PPs>1: this state has 2 possible pseudoparticle configurations. This happens only when all hybridizations are spin up or dn.


allstates: pseudoparticle configurations. this has 2 rows since sometimes PPs=2.
dPhi: delta_phi of pseudoparticle configurations. size is 2 since sometimes PPs=2 for given diag and dirspin.



performance:
on my laptop 1M steps takes ~10mins if Norder=6. But 1M is not very enough for order 6, but should be good for Norder=4.



Some potential issues:
Order 5 and 6 may suffer from the sign problem and they might be noisy.
I am not sure if my punishment for high order is reasonable for other temperatures. Even though I have reweighting, we'd better have reasonable distribution between orders before the first reweighting.
Markov chain is quite simple and should be improved.


