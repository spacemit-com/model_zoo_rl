/**
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 *
 * @file test_obs_term_action_mask.cpp
 * @brief Checks that fixed joints are masked in observations only when requested.
 */

#include "obs_term.h"

#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void RequireNear(float actual, float expected, const char *label) {
    // Written so that NaN fails as well.
    if (!(std::abs(actual - expected) <= 1.0e-6F)) {
        throw std::runtime_error(std::string(label) + " expected " +
        std::to_string(expected) + ", got " +
        std::to_string(actual));
    }
}

}  // namespace

int main() {
    try {
        rl_policy::ObsTermCalculator terms;
        rl_policy::ObsTermConfig config;
        config.fixed_actions = {false, true, false};
        terms.Init(config, {10.0, 20.0, 30.0}, {2, 0, 1}, 3);

        const std::array<double, 3> zero3 = {0.0, 0.0, 0.0};
        const std::array<double, 4> identity = {1.0, 0.0, 0.0, 0.0};
        std::vector<double> joint_pos = {12.0, 25.0, 37.0};
        std::vector<double> joint_vel = {4.0, 5.0, 6.0};
        std::vector<double> last_action = {0.1, 0.2, 0.3};
        float output[3] = {};

        terms.FillTermValues("dof_pos", zero3, zero3, 0.0, 0.0, 0.0,
            joint_pos, joint_vel, last_action, identity, zero3, output);
        RequireNear(output[0], 7.0F, "unmasked mapped joint position");
        RequireNear(output[1], 0.0F, "masked joint position");
        RequireNear(output[2], 5.0F, "unmasked mapped joint position 2");

        terms.FillTermValues("dof_vel", zero3, zero3, 0.0, 0.0, 0.0,
            joint_pos, joint_vel, last_action, identity, zero3, output);
        RequireNear(output[0], 6.0F, "unmasked mapped joint velocity");
        RequireNear(output[1], 0.0F, "masked joint velocity");
        RequireNear(output[2], 5.0F, "unmasked mapped joint velocity 2");

        terms.FillTermValues("last_action", zero3, zero3, 0.0, 0.0, 0.0,
            joint_pos, joint_vel, last_action, identity, zero3, output);
        RequireNear(output[0], 0.1F, "unmasked previous action");
        RequireNear(output[1], 0.0F, "masked previous action");
        RequireNear(output[2], 0.3F, "unmasked previous action 2");

        config.fixed_actions.clear();
        terms.Init(config, {10.0, 20.0, 30.0}, {2, 0, 1}, 3);
        terms.FillTermValues("dof_pos", zero3, zero3, 0.0, 0.0, 0.0,
            joint_pos, joint_vel, last_action, identity, zero3, output);
        RequireNear(output[1], 2.0F, "default joint position");
        terms.FillTermValues("dof_vel", zero3, zero3, 0.0, 0.0, 0.0,
            joint_pos, joint_vel, last_action, identity, zero3, output);
        RequireNear(output[1], 4.0F, "default joint velocity");
        terms.FillTermValues("last_action", zero3, zero3, 0.0, 0.0, 0.0,
            joint_pos, joint_vel, last_action, identity, zero3, output);
        RequireNear(output[1], 0.2F, "default previous action");
        std::cout << "fixed joint observation mask passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
