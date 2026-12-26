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

#pragma once

#include <optional>
#include <vector>

#include "localizer_core_internal.hpp"

namespace sloc::detail {

// Only for short-range continuation of an existing map fix. Neither fit
// is a global proposal, and neither may renew the reference scan.
struct TrackingFit {
  Pose2 pose;
  ScanObservation observation;
  double reference_overlap;
};

bool agrees_with_wheel(const Pose2& pose, const Pose2& wheel);

// Only for an established track. The failed IESKF estimate is a consistency
// check, never the returned observation or covariance.
std::optional<MatchResult> try_single_grid_fit(
    const Matcher& matcher, const MapField& field, const Scan& scan, const Pose2& pred,
    const FieldGnMatcher::IeskfResult& attempt, const MatchOptions& opt, const CoreConfig& cfg);

std::optional<TrackingFit> fit_balanced(const MapField& field, const Pose2& prior, const Scan& scan,
                                        const CoreConfig& cfg, bool confirming);

std::optional<TrackingFit> fit_reference(const MapField& field, const Pose2& prior,
                                         const Scan& scan, const CoreConfig& cfg,
                                         const std::vector<Vec2>& reference,
                                         const Pose2& reference_pose, const Pose2& odom_prior,
                                         const Pose2* map_fix = nullptr);
}  // namespace sloc::detail
