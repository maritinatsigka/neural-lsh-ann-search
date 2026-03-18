#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include "cli.hpp"
#include "dataset.hpp"
#include "ivfflat.hpp"
#include "utils.hpp"

int main(int argc, char** argv){
    CLI cli(argc, argv);

    if (!cli.has("-d") || !cli.has("-q") || !cli.has("-type") ||
        !cli.has("-ivfflat") || !cli.has("-knn_graph_out")) {
        std::cerr << "Usage:\n"
                  << "  ./search -d <data> -q <queries> -type <mnist|sift>\n"
                  << "          -ivfflat -kclusters <int> -nprobe <int> -N <int>\n"
                  << "          -knn_graph_out <file>\n";
        return 1;
    }

    std::string dpath = cli.get("-d");
    std::string qpath = cli.get("-q");
    std::string typeStr = cli.get("-type");
    std::string knn_out_path = cli.get("-knn_graph_out");

    //dataset type
    DataType dtype;
    if (typeStr == "mnist") dtype = DataType::MNIST;
    else if (typeStr == "sift") dtype = DataType::SIFT;
    else{
        std::cerr << "Error: -type must be 'mnist' or 'sift'\n";
        return 1;
    }

    //IVFFlat params
    int kclusters = cli.geti("-kclusters", 50);
    int nprobe = cli.geti("-nprobe", 5);
    int N = cli.geti("-N", 10);
    unsigned int seed = (unsigned int)cli.geti("-seed", 1);

    //load datasets
    std::vector<std::vector<double>> data, queries;
    if (!load_dataset(dpath, dtype, data) || !load_dataset(qpath, dtype, queries)){
        std::cerr << "Dataset loading failed\n";
        return 2;
    }
    if (data.empty() || queries.empty()){
        std::cerr << "Empty dataset or query set\n";
        return 2;
    }

    int n = (int)data.size();
    int dim = (int)data[0].size();

    //build IVFFlat index on data
    IVFFlat ivf(n, dim, kclusters, nprobe, seed);
    ivf.Build_index(data);

    //open output for k-NN graph
    std::ofstream knnout(knn_out_path);
    if (!knnout.is_open()){
        std::cerr << "Could not open knn_graph_out file: " << knn_out_path << "\n";
        return 3;
    }

    //for each query, write: qi n1 n2 ... nN
    for (int qi = 0; qi < (int)queries.size(); ++qi){
        const auto& q = queries[qi];
        std::vector<int> approx = ivf.ANN(q, N);
        knnout << qi;
        for (int id : approx) knnout << " " << id;
        knnout << "\n";
    }

    return 0;
}
