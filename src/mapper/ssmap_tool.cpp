// Copyright 2026 ruijianding
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "scan_slam/common/map_io.hpp"
#include "scan_slam/common/version.hpp"
#include "scan_slam/mapper/mapper_core.hpp"

namespace
{

void print_usage()
{
  std::cerr
    << "Usage:\n"
    << "  scan_ssmap_tool info <in.ssmap>\n"
    << "  scan_ssmap_tool prune-loop <in.ssmap> <out.ssmap> "
    << "--edge <idx> [--edge <idx2> ...] [--export-map <prefix>]\n";
}

int cmd_info(const std::string & in_path)
{
  sloc::MapperConfig cfg;
  cfg.async_loop_closure = false;
  cfg.enable_loop_closure = false;
  sloc::MapperCore mapper(cfg);
  std::string err;
  if (!mapper.loadSession(in_path, err)) {
    std::cerr << "ERROR: " << err << "\n";
    return 1;
  }
  const auto & g = mapper.poseGraph();
  std::cout
    << "ssmap=" << in_path
    << " used_backup=" << (mapper.lastLoadUsedBackup() ? 1 : 0)
    << " nodes=" << g.numNodes()
    << " edges=" << g.numEdges()
    << " loop_edges=" << g.numLoopEdges()
    << " finished_submaps=" << mapper.numFinishedSubmaps()
    << "\n";
  const auto & edges = g.edges();
  for (std::size_t i = 0; i < edges.size(); ++i) {
    if (!edges[i].is_loop_closure) {continue;}
    std::cout
      << "LOOP edge_idx=" << i
      << " from=" << edges[i].from_id
      << " to=" << edges[i].to_id
      << " dx=" << edges[i].measurement.x
      << " dy=" << edges[i].measurement.y
      << " dtheta=" << edges[i].measurement.theta
      << "\n";
  }
  return 0;
}

int cmd_prune_loop(int argc, char ** argv)
{
  if (argc < 5) {
    print_usage();
    return 2;
  }
  const std::string in_path = argv[2];
  const std::string out_path = argv[3];
  std::vector<std::size_t> edge_indices;
  std::string export_prefix;
  for (int i = 4; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--edge" && i + 1 < argc) {
      char * endp = nullptr;
      const std::uint64_t val = static_cast<std::uint64_t>(std::strtoull(argv[++i], &endp, 10));
      if (endp == nullptr || *endp != '\0') {
        std::cerr << "ERROR: invalid --edge index\n";
        return 2;
      }
      edge_indices.push_back(static_cast<std::size_t>(val));
    } else if (arg == "--export-map" && i + 1 < argc) {
      export_prefix = argv[++i];
    } else {
      std::cerr << "ERROR: unknown argument: " << arg << "\n";
      return 2;
    }
  }
  if (edge_indices.empty()) {
    std::cerr << "ERROR: at least one --edge <idx> is required\n";
    return 2;
  }
  std::sort(edge_indices.begin(), edge_indices.end(), std::greater<std::size_t>());
  edge_indices.erase(
    std::unique(edge_indices.begin(), edge_indices.end()), edge_indices.end());

  sloc::MapperConfig cfg;
  cfg.async_loop_closure = false;
  cfg.enable_loop_closure = false;
  sloc::MapperCore mapper(cfg);
  std::string err;
  if (!mapper.loadSession(in_path, err)) {
    std::cerr << "ERROR: " << err << "\n";
    return 1;
  }
  for (const std::size_t idx : edge_indices) {
    if (!mapper.removeLoopEdgeAndReoptimize(idx)) {
      std::cerr << "ERROR: edge_idx=" << idx << " is out of range or not a loop edge\n";
      return 1;
    }
  }
  if (!mapper.saveSession(out_path, err)) {
    std::cerr << "ERROR: " << err << "\n";
    return 1;
  }
  if (!export_prefix.empty()) {
    const auto grid = mapper.buildGlobalMap();
    if (!sloc::save_map_yaml(grid, export_prefix, err))
    {
      std::cerr << "ERROR: export map failed: " << err << "\n";
      return 1;
    }
  }
  std::cout
    << "OK pruned=" << edge_indices.size()
    << " remaining_loops=" << mapper.poseGraph().numLoopEdges()
    << " out=" << out_path << "\n";
  return 0;
}

}  // namespace

int main(int argc, char ** argv)
{
  if (argc > 1 && (std::string(argv[1]) == "--version" || std::string(argv[1]) == "-v")) {
    std::cout << sloc::version_banner() << "\n";
    return 0;
  }
  if (argc < 3) {
    print_usage();
    return 2;
  }
  const std::string sub = argv[1];
  if (sub == "info") {
    return cmd_info(argv[2]);
  }
  if (sub == "prune-loop") {
    return cmd_prune_loop(argc, argv);
  }
  print_usage();
  return 2;
}
