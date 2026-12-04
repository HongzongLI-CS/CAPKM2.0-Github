# CAPKM++ 2.0 for k-means clustering

This MATLAB implementation reinitializes weights during annealing and locally minimizes the power-mean objective at each annealing step. The [original CAPKM++ algorithm](https://github.com/HongzongLI-CS/CPKM-Github) repositions cluster centers after annealing. [Original paper](https://doi.org/10.1016/j.knosys.2022.109593)

Hongzong Li and Jun Wang, *CAPKM++2.0: An upgraded version of the collaborative annealing power k-means++ clustering algorithm*, Knowledge-Based Systems 262 (2023), 110241. [Paper and DOI](https://doi.org/10.1016/j.knosys.2022.110241) · [Open author manuscript at CityUHK](https://scholars.cityu.edu.hk/en/publications/capkm20-an-upgraded-version-of-the-collaborative-annealing-power-/)

### Quick Start

The demo uses MATLAB with the Statistics and Machine Learning Toolbox.

From the repository directory, run `Demo` in MATLAB. Set `id=1` for the bundled red wine quality data or `id=2` for the banana dataset. Both examples return cluster labels and the final objective value.

```matlab
[resulting_label,obj_value]=capkm_pro(X,p,n,m,eta,s,M,N);
[resulting_label,obj_value]=capkm_pro(X,p,n,m,eta,s);
[resulting_label,obj_value]=capkm_pro(X,p,n,m);
```

where $X$ is a dataset, $p$ is the number of clusters, $n$ is the number of samples, $m$ is the number of features, $\eta$ is the discount factor, $s$ is the initial power parameter, $M$ is the termination criteria, and $N$ is the population size.



### Contact

Welcome to contact me via e-mail if you have any questions (hongzong.li.cn@gmail.com or hongzli2-c@my.cityu.edu.hk)

