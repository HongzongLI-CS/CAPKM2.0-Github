# CAPKM++ 2.0 for k-means clustering

This MATLAB implementation addresses k-means initialization sensitivity by reinitializing weights during annealing and locally minimizing the power-mean clustering objective at each annealing step.

## Cite CAPKM++ 2.0

Hongzong Li and Jun Wang (2023). *CAPKM++2.0: An upgraded version of the collaborative annealing power k-means++ clustering algorithm*. Knowledge-Based Systems, 262, Article 110241. [DOI 10.1016/j.knosys.2022.110241](https://doi.org/10.1016/j.knosys.2022.110241)

```bibtex
@article{KBS-Li-Wang2023,
  author  = {Li, Hongzong and Wang, Jun},
  title   = {{CAPKM++2.0}: An upgraded version of the collaborative annealing power k-means++ clustering algorithm},
  journal = {Knowledge-Based Systems},
  year    = {2023},
  volume  = {262},
  pages   = {110241},
  doi     = {10.1016/j.knosys.2022.110241}
}
```

[Open author manuscript at CityUHK](https://scholars.cityu.edu.hk/en/publications/capkm20-an-upgraded-version-of-the-collaborative-annealing-power-/)

The [original CAPKM++ implementation](https://github.com/HongzongLI-CS/CPKM-Github) repositions cluster centers after annealing. [Original paper](https://doi.org/10.1016/j.knosys.2022.109593)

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
