#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
using Mat = std::vector<std::vector<int>>;
using Real = std::vector<double>;
using Rows = std::vector<Real>;
constexpr int I=22, B=8;
inline constexpr int first[B+1]={0,3,6,9,12,15,18,20,22};
struct View {
    int n;
    Mat prev,cache;
    Real ram,ssd,cores,link,mem,disk,image,out,in,par,scratch;
    Rows cpu,demand,lat;
    std::vector<Mat> path;
};
