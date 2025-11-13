#include <iostream>
#include <fstream>
#include <vector>
#include <set>
#include <map>
#include <algorithm>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include "metis.h"
#include <numeric>
#include <chrono>
#include <filesystem>
#include <queue>
#include <unordered_set>
#include <vector>
struct NeighborView
{
    int *ptr;
    int len;
};

std::map<std::string, std::vector<double>> get_cached_nodes_dynamic(
    const std::map<int, std::vector<int>> &partitioned_training_nodes,
    const std::unordered_map<int, NeighborView> &neighbor_cache,
    int d,
    int num_nodes,
    const std::string &filetag,
    int start, std::map<int, std::unordered_set<int>> border_nodes_map, int num_parts, int size_cache, std::unordered_set<idx_t> cached_nodes_static, std::vector<int> xadj, std::vector<int> cross_partition_degree)
{
    std::vector<double> hit_rates;
    std::vector<double> cache_utilizations;
    std::vector<double> cache_count;
    std::vector<int> last_visited(num_nodes, -1);
    std::vector<double> percent_nodes_replaced;
    std::vector<double> hit_rates_static;
    std::vector<double> cache_utilizations_static;
    std::vector<double> cache_count_static;
    std::vector<double> percent_nodes_replaced_static;
    double total_hit_rate = 0.0;
    double total_hit_rate_static = 0.0;
    int num_partitions = 0;
    std::set<idx_t> expanded_cached_nodes_past;
    for (int i = 0; i < d; i++)
    {
        bool limit = false;
        std::unordered_set<int> cached_nodes_dynamic;
        std::set<idx_t> expanded_cached_nodes;

        cached_nodes_dynamic = border_nodes_map[i];
        for (auto node : cached_nodes_dynamic)
        {
            if (expanded_cached_nodes.size() >= size_cache)
            {
                limit = true;
                break;
            }
            if (expanded_cached_nodes.size() < size_cache)
            {
                expanded_cached_nodes.insert(node);
            }

            auto it1 = neighbor_cache.find(node);
            if (it1 == neighbor_cache.end())
                continue;

            NeighborView first_hop = it1->second;
            for (int m = 0; m < first_hop.len; ++m)
            {
                if (cross_partition_degree[first_hop.ptr[m]] > 1)
                {
                    expanded_cached_nodes.insert(first_hop.ptr[m]);
                }
                if (expanded_cached_nodes.size() >= size_cache)
                {
                    limit = true;
                    break;
                }
            }
            if (limit)
                break;
        }
        int partition_id = i;
        std::vector<int> entry = partitioned_training_nodes.at(i);
        std::vector<int> &nodes = const_cast<std::vector<int> &>(entry);
        std::vector<int> unique_nodes_in_partition;
        unique_nodes_in_partition.reserve(nodes.size() * 500);
        for (int node : nodes)
        {
            auto it1 = neighbor_cache.find(node);
            if (it1 == neighbor_cache.end())
                continue;

            NeighborView first_hop = it1->second;
            for (int m = 0; m < first_hop.len; ++m)
            {
                int first = first_hop.ptr[m];
                if (last_visited[first] != partition_id)
                {
                    last_visited[first] = partition_id;
                    unique_nodes_in_partition.push_back(first);
                }

                auto it2 = neighbor_cache.find(first);
                if (it2 == neighbor_cache.end())
                    continue;

                NeighborView second_hop = it2->second;
                for (int n = 0; n < second_hop.len; ++n)
                {
                    int second = second_hop.ptr[n];
                    if (last_visited[second] != partition_id)
                    {
                        last_visited[second] = partition_id;
                        unique_nodes_in_partition.push_back(second);
                    }
                }
            }
        }

        int hits = 0;
        int hits_static = 0;
        for (int node : unique_nodes_in_partition)
        {
            if (expanded_cached_nodes.find(node) != expanded_cached_nodes.end())
                hits++;
            if (cached_nodes_static.find(node) != cached_nodes_static.end())
                hits_static++;
        }
        double cache_utilization = (double(hits) / expanded_cached_nodes.size()) * 100;
        cache_utilizations.push_back(cache_utilization);
        cache_count.push_back(expanded_cached_nodes.size());
        std::cout << "cache utilization dyanmic: " << partition_id << " are: " << cache_utilization << "\n";
        double hit_rate = unique_nodes_in_partition.empty() ? 0.0
                                                            : static_cast<double>(hits) / unique_nodes_in_partition.size();
        std::cout << "hit rate dynamic: " << partition_id << " is: " << hit_rate * 100 << "\n";
        std::set<int> diff2;
        if (i > 0)
        {

            std::set_difference(expanded_cached_nodes.begin(), expanded_cached_nodes.end(),
                                expanded_cached_nodes_past.begin(), expanded_cached_nodes_past.end(),
                                std::inserter(diff2, diff2.begin()));
            double number_nodes_exchanged = double(diff2.size()) / double(expanded_cached_nodes.size());
            percent_nodes_replaced.push_back(number_nodes_exchanged * 100);
            // std::cout << "the number of nodes in present cache not in the past cache is: " << number_nodes_exchanged*100 << "\n";
        }
        else
        {
            percent_nodes_replaced.push_back(100.0);
        }
        expanded_cached_nodes_past = expanded_cached_nodes;
        total_hit_rate += hit_rate;
        hit_rates.push_back(hit_rate * 100);

        double cache_utilization_static = (double(hits_static) / cached_nodes_static.size()) * 100;
        std::cout
            << "cache utilization static: " << partition_id << " are: " << cache_utilization_static << "\n";
        double hit_rate_static = unique_nodes_in_partition.empty() ? 0.0
                                                                   : static_cast<double>(hits_static) / unique_nodes_in_partition.size();
        std::cout << "hit rate static:" << partition_id << " is: " << hit_rate_static * 100 << "\n";
        total_hit_rate_static += hit_rate_static;
        cache_utilizations_static.push_back(cache_utilization_static);
        cache_count_static.push_back(cached_nodes_static.size());
        hit_rates_static.push_back(hit_rate_static * 100);
        percent_nodes_replaced_static.push_back(0.0);
        num_partitions++;
    }
    std::cout << "Avg hit rate (dynamic) " << total_hit_rate / num_partitions << "\n";
    std::cout << "Avg hit rate (static) " << total_hit_rate_static / num_partitions << "\n";
    std::map<std::string, std::vector<double>> return_values;
    return_values["hit_rate_dynamic"] = hit_rates;
    return_values["cache_utilization_dynamic"] = cache_utilizations;
    return_values["cache_counts_dynamic"] = cache_count;
    return_values["replacement_dynamic"] = percent_nodes_replaced;
    return_values["hit_rate_static"] = hit_rates_static;
    return_values["cache_utilization_static"] = cache_utilizations_static;
    return_values["cache_counts_static"] = cache_count_static;
    return_values["replacement_static"] = percent_nodes_replaced_static;
    return return_values;
}

NeighborView get_neighbors_ptr(int node, const std::vector<int> &xadj, const std::vector<int> &adjncy)
{
    NeighborView nv;
    if (node < 0 || node >= static_cast<int>(xadj.size()) - 1)
    {
        nv.ptr = nullptr;
        nv.len = 0;
        return nv;
    }
    nv.ptr = const_cast<int *>(adjncy.data() + xadj[node]); // pointer into adjncy
    nv.len = xadj[node + 1] - xadj[node];
    return nv;
}

int main(int argc, char *argv[])
{
    using idx_t = int;
    using real_t = float;
    if (argc < 4)
    {
        std::cerr << "Usage: " << argv[0]
                  << " <dataset_tag> <num_partitions> <group_size_d> <type>\n";
        return 1;
    }

    std::string file_tag = argv[1];
    idx_t num_parts = std::atoi(argv[2]);
    idx_t d = std::atoi(argv[3]);
    bool directed = false; // fallback default value
    if (argc >= 5)         // 5th argument present
    {
        directed = true;
        std::cout << "directed graph \n";
    }
    namespace fs = std::filesystem;
    std::string filename = "timing_log.csv";
    bool file_exists = fs::exists(filename);

    std::ofstream csv(filename, std::ios::app);
    if (!csv)
    {
        std::cerr << "Error opening/creating " << filename << "\n";
        return 1;
    }

    if (!file_exists)
    {
        csv << "Dataset,num_partitions,edge_cuts,num_caches,partition_time,preprocessing_time,"
               "cache_time\n";
    }
    std::string train_filename = "train_nodes/train_nodes_" + file_tag + ".txt";
    std::string graph_filename = "graph_data/graph_data_" + file_tag + ".txt";
    std::set<idx_t> train_nodes;
    std::ifstream train_file(train_filename);
    if (!train_file)
    {
        std::cerr << "Error opening " << train_filename << "\n";
        return 1;
    }
    idx_t tnode;
    while (train_file >> tnode)
        train_nodes.insert(tnode);
    train_file.close();

    std::ifstream input_file(graph_filename);
    if (!input_file)
    {
        std::cerr << "Error opening " << graph_filename << "\n";
        return 1;
    }

    idx_t num_nodes;
    input_file >> num_nodes;

    std::vector<idx_t> xadj(num_nodes + 1);
    for (idx_t i = 0; i <= num_nodes; ++i)
        input_file >> xadj[i];

    std::vector<idx_t> adjncy;
    idx_t neighbor;
    while (input_file >> neighbor)
        adjncy.push_back(neighbor);

    input_file.close();
    std::vector<idx_t> parts(num_nodes);
    idx_t ncon = 1;
    std::vector<idx_t> vwgt(num_nodes * ncon, 0);
    idx_t edgecut;
    std::unordered_set<int> train_set(train_nodes.begin(), train_nodes.end());
    for (idx_t i = 0; i < num_nodes; ++i)
    {
        // vwgt[i * ncon + 0] = 1;
        vwgt[i * ncon + 1] = train_set.count(i) ? 1 : 0;
    }
    // std::vector<idx_t> egwt(xadj[num_nodes] , 1);
    // for(int node:train_nodes){
    //     for (int j = xadj[node]; j < xadj[node + 1]; ++j)
    //     {
    //         egwt[j] = 10;
    //         int neighbor = adjncy[j];
    //         for (int k = xadj[neighbor]; k < xadj[neighbor+1]; k ++) {
    //             egwt[k] = 5;
    //         }
    //     }
    // }
    idx_t *vsize = nullptr;
    idx_t *egwt = nullptr;
    // idx_t *vwgt = nullptr;
    real_t *tpwgts = nullptr;
    real_t *ubvec = nullptr;
    auto start_time = std::chrono::high_resolution_clock::now();
    idx_t options[METIS_NOPTIONS];
    METIS_SetDefaultOptions(options);
    int result = METIS_PartGraphKway(&num_nodes, &ncon, xadj.data(), adjncy.data(),
                                     vwgt.data(), vsize, egwt, &num_parts,
                                     tpwgts, ubvec, options, &edgecut, parts.data());

    std::cout << "Number of cut edges: " << edgecut << "\n";
    auto end_time = std::chrono::high_resolution_clock::now();
    auto partition_time = std::chrono::duration<double>(end_time - start_time).count();
    std::cout << "time taken to partition is " << partition_time << "s" << "number of partitions: " << num_parts << "\n";
    if (result != METIS_OK)
    {
        std::cerr << "METIS failed!\n";
        return 1;
    }
    std::vector<int> cross_partition_degree(num_nodes, 0);

    for (int u = 0; u < num_nodes; ++u)
    {
        std::unordered_set<int> neighbor_parts;
        for (int j_idx = xadj[u]; j_idx < xadj[u + 1]; ++j_idx)
        {
            int v = adjncy[j_idx];
            if (parts[v] != parts[u])
            {
                neighbor_parts.insert(parts[v]);
            }
        }
        cross_partition_degree[u] = neighbor_parts.size();
    }
    std::string cut_edges_filename = "cut-edges/cut_edges_" + file_tag + "_" + std::to_string(num_parts) + ".txt";
    std::ofstream cut_file(cut_edges_filename);
    std::map<int, std::unordered_set<int>> border_nodes_map;
    std::unordered_set<int> border_nodes;
    if (!cut_file.is_open())
    {
        std::cerr << "Error opening cut_edges.txt\n";
    }
    else
    {
        for (int i = 0; i < num_nodes; ++i)
        {
            int part_i = parts[i];
            int start_i = xadj[i];
            int end_i = xadj[i + 1];

            for (int j_idx = start_i; j_idx < end_i; ++j_idx)
            {
                int j = adjncy[j_idx];
                int part_j = parts[j];

                if (part_i == part_j || part_i > part_j)
                    continue;

                cut_file << i << " " << j << " " << part_i << " " << part_j << "\n";

                auto &borderA = border_nodes_map[part_i];
                auto &borderB = border_nodes_map[part_j];

                borderA.insert(i);
                borderA.insert(j);
                borderB.insert(i);
                borderB.insert(j);

                // borderA.insert(adjncy.begin() + start_i, adjncy.begin() + end_i);
                // borderB.insert(adjncy.begin() + start_i, adjncy.begin() + end_i);

                // int start_j = xadj[j];
                // int end_j = xadj[j + 1];
                // borderA.insert(adjncy.begin() + start_j, adjncy.begin() + end_j);
                // borderB.insert(adjncy.begin() + start_j, adjncy.begin() + end_j);
            }
        }
    }
    std::cout << "done processing border nodes \n";
    std::map<int, std::unordered_set<int>> sorted_border_nodes;

    for (auto &[index, nodes_set] : border_nodes_map)
    {
        std::vector<int> nodes(nodes_set.begin(), nodes_set.end());

        std::sort(nodes.begin(), nodes.end(),
                  [&](int a, int b)
                  {
                      return cross_partition_degree[a] > cross_partition_degree[b];
                  });

        std::unordered_set<int> sorted_set(nodes.begin(), nodes.end());

        sorted_border_nodes[index] = std::move(sorted_set);
    }

    cut_file.close();
    std::cout << "Cut edges written to cut_edges.txt\n";

    if (directed)
    {
        std::string graph_filename_directed = "graph_data_" + file_tag + "_directed.txt";
        std::cout << "since the file is directed reading the graph structure";
        std::ifstream input_file(graph_filename_directed);
        if (!input_file)
        {
            std::cerr << "Error opening " << graph_filename << "\n";
            return 1;
        }

        idx_t num_nodes;
        input_file >> num_nodes;

        std::vector<idx_t> xadj(num_nodes + 1);
        for (idx_t i = 0; i <= num_nodes; ++i)
            input_file >> xadj[i];

        std::vector<idx_t> adjncy;
        idx_t neighbor;
        while (input_file >> neighbor)
            adjncy.push_back(neighbor);

        input_file.close();
    }

    std::map<int, std::vector<int>> partitioned_training_nodes;
    for (int train_node : train_nodes)
    {
        if (train_node >= 0 && train_node < num_nodes)
        {
            int partition = parts[train_node];
            partitioned_training_nodes[partition].push_back(train_node);
        }
    }
    std::unordered_map<int, NeighborView> neighbor_cache;
    std::cout << "\n --------------  preprocessing to get all neighbors ---------------- \n";
    start_time = std::chrono::high_resolution_clock::now();
    for (int node : train_nodes)
    {
        NeighborView first_hop = get_neighbors_ptr(node, xadj, adjncy);
        neighbor_cache[node] = first_hop;
        for (int i = 0; i < first_hop.len; ++i)
        {
            int first = first_hop.ptr[i];
            if (neighbor_cache.find(first) == neighbor_cache.end())
            {
                NeighborView second_hop = get_neighbors_ptr(first, xadj, adjncy);
                neighbor_cache[first] = second_hop;
            }
        }
    }
    end_time = std::chrono::high_resolution_clock::now();
    auto preprocessing_time = std::chrono::duration<double>(end_time - start_time).count();
    std::cout << "-------------preprocessing done----------------- \n";
    start_time = std::chrono::high_resolution_clock::now();
    int start = 0;
    int end = start + d;
    std::string cached_node_filename = "cached_nodes/cached_nodes_" + file_tag + ".txt";
    std::unordered_set<idx_t> cached_nodes;
    std::ifstream cached_file(cached_node_filename);
    if (!cached_file)
        return 1;
    idx_t cnode;
    while (cached_file >> cnode)
    {
        cached_nodes.insert(cnode);
    }
    cached_file.close();
    std::map<std::string, std::vector<double>> return_values;
    start_time = std::chrono::high_resolution_clock::now();
    return_values = get_cached_nodes_dynamic(
        partitioned_training_nodes,
        neighbor_cache,
        end,
        num_nodes, cached_node_filename, start, sorted_border_nodes, num_parts, cached_nodes.size(), cached_nodes, xadj, cross_partition_degree);
    std::vector<double> hit_rate2 = return_values["hit_rate_dynamic"];
    std::vector<double> cache_utilization2 = return_values["cache_utilization_dynamic"];
    std::vector<double> cache_count2 = return_values["cache_counts_dynamic"];
    std::vector<double> percentage_replacement2 = return_values["replacement_dynamic"];
    std::vector<double> hit_rate1 = return_values["hit_rate_static"];
    std::vector<double> cache_utilization1 = return_values["cache_utilization_static"];
    std::vector<double> cache_count1 = return_values["cache_counts_static"];
    std::vector<double> percentage_replacement1 = return_values["replacement_static"];
    end_time = std::chrono::high_resolution_clock::now();
    auto cache_time2 = std::chrono::duration<double>(end_time - start_time).count();
    csv << file_tag << "," << num_parts << "," << edgecut << "," << cached_nodes.size() << "," << partition_time << "," << preprocessing_time << "," << cache_time2 << "\n";
    namespace fs2 = std::filesystem;
    std::string filename2 = "cache_analysis_" + file_tag + "_" + std::to_string(num_parts) + ".csv";
    bool file_exists2 = fs2::exists(filename2);
    std::ofstream cache_file(filename2, std::ios::app);
    if (!cache_file)
    {
        std::cerr << "Error opening/creating " << filename << "\n";
        return 1;
    }
    cache_file << "hit_rate" << "," << "cache_utilization" << "," << "cache_count " << "replacement(%)" << "\n";
    for (int i = 0; i < num_parts; i++)
    {
        cache_file << hit_rate2[i] << "," << cache_utilization2[i] << "," << cache_count2[i] << "," << percentage_replacement2[i] << "\n";
    }
    cache_file << "hit_rate" << "," << "cache_utilization" << "," << "cache_count " << "replacement(%)" << "\n";
    for (int i = 0; i < num_parts; i++)
    {
        cache_file << hit_rate1[i] << "," << cache_utilization1[i] << "," << cache_count1[i] << "," << percentage_replacement1[i] << "\n";
    }
    cache_file.close();
    csv.close();
    return 0;
}
