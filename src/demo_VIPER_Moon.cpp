// =============================================================================
// PROJECT CHRONO - http://projectchrono.org
//
// Copyright (c) 2026 projectchrono.org
// All rights reserved.
//
// Use of this source code is governed by a BSD-style license that can be found
// in the LICENSE file at the top level of the distribution and at
// http://projectchrono.org/license-chrono.txt.
// =============================================================================
//
// VIPER on a georeferenced Mons Mouton crop. All local coordinates are in meters.
// =============================================================================

#include <algorithm>
#include <functional>
#include <cstdint>
#include <chrono>
#include <cmath>
#include <string_view>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime_api.h>

#include "HeightGrid.h"

#include "chrono/core/ChDataPath.h"
#include "chrono/utils/ChBodyGeometry.h"
#include "chrono/physics/ChSystemNSC.h"
#include "chrono_fsi/sph/ChFsiSystemSPH.h"
#include "chrono_fsi/sph/ChFsiTerrainWindow.h"
#include "chrono_models/robot/viper/Viper.h"

using namespace chrono;
using namespace chrono::fsi;
using namespace chrono::fsi::sph;
using namespace chrono::viper;

namespace {

constexpr double spacing = 1.0 / 32;
constexpr double radius = 6 * spacing;
constexpr double width = 8 * spacing;
constexpr double step = 5e-4;
constexpr int side = 5, cells = 48, layers = 12;
constexpr double pitch = cells * spacing;
constexpr int duration = 160;
constexpr int capture_steps = 160;
constexpr double half_wheelbase = 0.6418;
constexpr double half_track = 0.6098;
using Clock = std::chrono::steady_clock;
const ChVector3d gravity(0, 0, -1.62);

size_t Used() {
    size_t avail, total;
    if (cudaMemGetInfo(&avail, &total))
        throw std::runtime_error("cudaMemGetInfo");
    return total - avail;
}

size_t ResidentBytes() {
    std::ifstream in("/proc/self/status");
    std::string line;
    while (std::getline(in, line))
        if (line.find("VmRSS:") == 0)
            return std::stoull(line.substr(6)) * 1024;
    throw std::runtime_error("VmRSS unavailable");
}

class DriverStep : public ChFsiSystem::MBDCallback {
  public:
    DriverStep(ChSystemNSC& system, Viper& rover) : m_system(system), m_rover(rover) {}

    void Advance(double dt, double) override {
        m_rover.Update();
        if (!m_system.DoStepDynamics(dt))
            throw std::runtime_error("Multibody step failed");
    }

  private:
    ChSystemNSC& m_system;
    Viper& m_rover;
};

// Follow a continuous figure eight. The diagonal crosses the outbound leg at x = 22.5 m.
class Course {
  public:
    Course() {
        constexpr double r = 4.8;
        constexpr double length = 45;
        for (int i = 0; i <= 900; ++i)
            Add(i * 0.05, 0);
        for (int i = 1; i <= 300; ++i) {
            double a = CH_PI * i / 300;
            Add(length + r * std::sin(a), r * (1 - std::cos(a)));
        }
        for (int i = 1; i <= 1000; ++i) {
            double a = i / 1000.;
            Add(length * (1 - a), 2 * r * std::cos(a * CH_PI));
        }
        for (int i = 1; i <= 300; ++i) {
            double a = CH_PI * i / 300;
            Add(-r * std::sin(a), -r * (1 + std::cos(a)));
        }
        for (int i = 1; i <= 200; ++i)
            Add(i * 0.05, 0);
    }

    void Drive(double t, Viper& rover, ViperDirectControl& driver) {
        const auto p = rover.GetChassisPos();
        const auto forward = rover.GetChassisRot().Rotate(ChVector3d(1, 0, 0));
        auto distance = [&](size_t j) { return (path[j] - p).Length2(); };
        while (cursor + 1 < path.size() && distance(cursor + 1) < distance(cursor))
            ++cursor;
        size_t target = cursor;
        while (target + 1 < path.size() && arc[target] - arc[cursor] < 1.85)
            ++target;
        const auto delta = path[target] - p;
        double lateral = forward.x() * delta.y() - forward.y() * delta.x();
        double squared = delta.x() * delta.x() + delta.y() * delta.y();
        double curvature = 2 * lateral / std::max(0.1, squared);
        double request = std::clamp(std::atan(half_wheelbase * curvature), -0.21, 0.21);
        steering += std::clamp(request - steering, -0.18 * step, 0.18 * step);
        double remaining = arc.back() - arc[cursor] - 7.0;
        double ramp = std::min({(t - 1.2) / 4, (duration - t - 1.2) / 4, std::sqrt(std::max(0., remaining / 1.75))});
        double omega = 4.20 * std::clamp(ramp, 0., 1.);
        double tangent = std::tan(steering);
        double turn = half_track * tangent / half_wheelbase;
        double l = omega * std::hypot(1 - turn, tangent);
        double r = omega * std::hypot(1 + turn, tangent);
        double left = std::atan(tangent / (1 - turn));
        double right = std::atan(tangent / (1 + turn));
        driver.SetDirectControl({l, r, l, r}, {left, right, left, right}, {});
    }

  private:
    void Add(double x, double y) {
        ChVector3d p(x, y, 0);
        arc.push_back(path.empty() ? 0. : arc.back() + (p - path.back()).Length());
        path.push_back(p);
    }

    std::vector<ChVector3d> path;
    std::vector<double> arc;
    size_t cursor = 0;
    double steering = 0;
};

void Run(const char* filename, const char* features, bool record, bool smoke, int slope) {
    const HeightGrid grid(filename, features);
    const double datum = grid(0, 0);
    const bool probe = slope >= 0;
    const auto terrain = [&](double x, double y) { return probe ? datum + x * std::tan(slope * CH_PI / 180) : grid(x, y); };
    Course course;
    SetChronoDataPath(VIPER_DATA_DIR);
    ChSystemNSC system;
    system.SetNumThreads(1);
    ChFsiFluidSystemSPH sph;
    ChFsiSystemSPH fsi(&system, &sph);
    fsi.SetVerbose(false);
    sph.EnableGPUErrorCheck(false);
    fsi.SetStepSizeCFD(step);
    fsi.SetStepsizeMBD(step);
    fsi.SetCouplingScheme(ChFsiSystem::CouplingScheme::SEQUENTIAL);
    sph.SetGravitationalAcceleration(gravity);
    ChFsiFluidSystemSPH::SoilProperties soil;
    soil.density = 1580;
    soil.Young_modulus = 1e6;
    soil.Poisson_ratio = 0.3;
    soil.mu_I0 = 0.04;
    soil.mu_fric_s = std::tan(46 * CH_PI / 180);
    soil.mu_fric_2 = soil.mu_fric_s;
    soil.average_diam = 0.005;
    soil.cohesion_coeff = 900;  // Nominal lunar soil, not site calibrated.
    sph.SetCrmSPH(soil);

    ChFsiFluidSystemSPH::SPHParameters params;
    params.kernel_type = KernelType::CUBIC_SPLINE;
    params.shifting_method = ShiftingMethod::XSPH;
    params.integration_scheme = IntegrationScheme::RK2;
    params.initial_spacing = spacing;
    params.d0_multiplier = 1.2;
    params.artificial_viscosity = 0.5;
    params.viscosity_method = ViscosityMethod::ARTIFICIAL_UNILATERAL;
    params.boundary_method = BoundaryMethod::ADAMI;
    params.use_variable_time_step = false;
    params.num_proximity_search_steps = 4;
    sph.SetSPHParameters(params);

    fsi.SetGravitationalAcceleration(sph.GetGravitationalAcceleration());

    // The geometry overload transforms wheel reference coordinates into the body's principal frame.
    auto wheel_geometry = chrono_types::make_shared<utils::ChBodyGeometry>();
    wheel_geometry->coll_cylinders.emplace_back(VNULL, Q_ROTATE_Z_TO_Y, radius, width);
    // Each transverse grouser is one additional row of BCE markers at this resolution.
    for (int g = 0; g < 16; ++g) {
        auto rot = QuatFromAngleY(g * CH_2PI / 16);
        auto center = rot.Rotate(ChVector3d(radius + 0.70 * spacing, 0, 0));
        const ChVector3d size(0.25 * spacing, width, 0.25 * spacing);
        wheel_geometry->coll_boxes.emplace_back(center + rot.Rotate(ChVector3d(size.x(), 0, size.z()) * 0.5), rot, size);
    }
    Viper rover(&system, ViperWheelType::CylWheel);
    auto driver = chrono_types::make_shared<ViperDirectControl>();
    rover.SetDriver(driver);
    rover.SetChassisVisualization(false);
    rover.SetWheelVisualization(false);
    rover.SetSuspensionVisualization(false);
    for (auto& wheel : rover.GetWheels())
        wheel->EnableCollision(false);
    // Align the rover to the local grade before the initial settling interval.
    double roll = std::atan((terrain(0, half_track) - terrain(0, -half_track)) / (2 * half_track));
    double tilt = std::atan((terrain(-half_wheelbase, 0) - terrain(half_wheelbase, 0)) / (2 * half_wheelbase));
    auto orientation = QuatFromAngleY(tilt) * QuatFromAngleX(roll);
    rover.Initialize(ChFramed(ChVector3d(0, 0, datum + radius + 1.2 * spacing + (probe ? 0.5 : 0.)), orientation));
    if (probe)
        rover.GetChassis()->GetBody()->SetFixed(true);
    const auto wheels = rover.GetWheels();
    for (auto& wheel : wheels)
        fsi.AddRigidBody(wheel->GetBody(), wheel_geometry, false);
    fsi.RegisterMBDCallback(chrono_types::make_shared<DriverStep>(system, rover));
    sph.SetActiveDomainCylinder(0.44);
    ChFsiTerrainWindow::Config config;
    config.tile_cells = cells;
    config.tiles_per_side = side;
    config.layers = layers;
    config.min_height = -2.25;
    config.max_height = 2.25;
    config.vertical_origin_step = 0.25;
    config.height = std::cref(terrain);
    config.host_cache_bytes = 512 * 1024;
    config.cache_directory = ".";
    ChFsiTerrainWindow window(sph, config, rover.GetChassisPos());
    fsi.Initialize();
    fsi.SynchronizeDevice();
    const auto n = sph.GetNumFluidMarkers();
    std::cout << "markers," << n << "," << sph.GetNumBoundaryMarkers() << "," << sph.GetNumRigidBodyMarkers() << std::endl;
    if (probe) {
        const auto initial = sph.GetParticlePositions(MarkerGroup::FLUID);
        const auto properties = sph.GetParticleFluidProperties(MarkerGroup::FLUID);
        double max_error = 0;
        for (size_t i = 0; i < n; ++i) {
            const double depth = (0.5 + (i / (cells * cells)) % layers) * spacing;
            double p = soil.density * (-gravity.z()) * depth + sph.GetBasePressure();
            max_error = std::max(max_error, std::abs(p - properties.at(i).y()));
        }
        for (int i = 0; i < 2000; ++i)
            fsi.DoStepDynamics(step);
        fsi.SynchronizeDevice();
        const auto final = sph.GetParticlePositions(MarkerGroup::FLUID);
        const auto velocity = sph.GetParticleVelocities(MarkerGroup::FLUID);
        double displacement = 0, speed = 0;
        for (size_t i = 0; i < n; ++i) {
            auto d = (final.at(i) - initial.at(i)).Length();
            auto v = velocity.at(i).Length();
            if (!std::isfinite(d) || !std::isfinite(v))
                throw std::runtime_error("Non-finite inclined bed");
            displacement = std::max(displacement, d);
            speed = std::max(speed, v);
        }
        std::cout << "slope," << slope << "," << max_error << "," << displacement << "," << speed << std::endl;
        return;
    }
    std::ofstream trace("telemetry.csv"), shifts("shifts.csv"), check("check.csv"), particles;
    for (auto out : {&trace, &shifts, &check}) {
        out->exceptions(std::ios::badbit | std::ios::failbit);
        *out << std::setprecision(17);
    }
    trace << "step,sim_s,wall_s,distance_m,speed_mps,vx_mps,vy_mps,vram_bytes,rss_bytes,cx,cy,shifts,generated,restored,disk_restores,ram_bytes,disk_bytes,disk_tiles";
    for (int k = 0; k < 17; ++k)
        for (auto name : {"x", "y", "z", "qw", "qx", "qy", "qz"})
            trace << "," << name << k;
    for (int w = 0; w < 4; ++w)
        trace << ",fx" << w << ",fy" << w << ",fz" << w;
    trace << "\n";
    shifts << "time_s,x,y,cx,cy,shifts,generated,restored,disk_restores,prefetched,ram_bytes,disk_bytes,handoff_ms,vertical_origin_m,block_reads\n";
    check << "time_s,tile_x,tile_y,loaded_from_disk_in_strip,markers,mismatched_positions,peak_delta_m,peak_vertical_change_m\n";
    if (record) {
        particles.exceptions(std::ios::badbit | std::ios::failbit);
        particles.open("particles.xyz", std::ios::binary);
    }
    auto begin = Clock::now();
    const auto elapsed = [&]() { return std::chrono::duration<double>(Clock::now() - begin).count(); };
    int cx = 0, cy = 0;
    double distance = 0;
    double capture = 0;
    int matched = 0;
    constexpr int witness_x = 13;
    constexpr int witness_y = 0;
    constexpr size_t count = layers * cells * cells;
    constexpr size_t offset = (side * (witness_y % side) + witness_x % side) * count;
    std::vector<ChVector3d> reference;
    std::vector<float> xyz(record ? n * 3 : 0);
    bool left = false;
    size_t strip_disk = 0;
    const int last_step = int(std::lround((smoke ? 26 : duration) / step));
    for (int i = 0; i <= last_step; ++i) {
        double t = i * step;
        auto pos = rover.GetChassisPos();
        const auto old = window.GetStats();
        const auto tick = Clock::now();
        if (window.Synchronize(pos)) {
            double ms = 1000 * std::chrono::duration<double>(Clock::now() - tick).count();
            auto a = window.GetStats();
            if (a.cached_bytes > config.host_cache_bytes || n != sph.GetNumFluidMarkers())
                throw std::runtime_error("Memory bound exceeded");
            cx = int(std::floor(pos.x() / pitch + 0.5));
            cy = int(std::floor(pos.y() / pitch + 0.5));
            shifts << t << "," << pos.x() << "," << pos.y() << "," << cx << "," << cy << "," << a.shifts << "," << a.generated << "," << a.restored << "," << a.disk_restores << ","
                   << a.prefetched << "," << a.cached_bytes << "," << a.disk_bytes << "," << ms << "," << window.GetSoilBounds().max.z() - config.max_height << "," << grid.Reads()
                   << std::endl;
            strip_disk = a.disk_restores - old.disk_restores;
            if (cx > witness_x + side / 2)
                left = true;
        }
        if (i % capture_steps == 0) {
            fsi.SynchronizeDevice();
            if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess)
                throw std::runtime_error("CUDA execution failed");
            const auto now = i == 0 ? 0.0 : elapsed();
            const auto a = window.GetStats();
            const auto vel = rover.GetChassisVel();
            const bool sample_tile = cx == witness_x + side / 2 && cy == 0 && !matched;
            std::vector<ChVector3d> points;
            if (record || sample_tile) {
                points = sph.GetParticlePositions(MarkerGroup::FLUID);
                if (points.size() != n)
                    throw std::runtime_error("Missing fluid markers");
            }
            if (record) {
                for (size_t j = 0; j < points.size(); ++j) {
                    const auto& p = points[j];
                    if (!std::isfinite(p.Length2()))
                        throw std::runtime_error("Nonfinite soil position");
                    xyz[3 * j] = float(p.x() - cx * pitch);
                    xyz[3 * j + 1] = float(p.y() - cy * pitch);
                    xyz[3 * j + 2] = float(p.z() - datum);
                }
                particles.write(reinterpret_cast<const char*>(xyz.data()), xyz.size() * sizeof(float));
            }
            trace << i << "," << t << "," << now << "," << distance << "," << std::hypot(vel.x(), vel.y()) << "," << vel.x() << "," << vel.y() << "," << Used() << ","
                  << ResidentBytes() << "," << cx << "," << cy << "," << a.shifts << "," << a.generated << "," << a.restored << "," << a.disk_restores << "," << a.cached_bytes
                  << "," << a.disk_bytes << "," << a.disk_tiles;
            auto pose = [&](auto part) {
                auto p = part->GetPos();
                auto q = part->GetRot();
                trace << "," << p.x() << "," << p.y() << "," << (p.z() - datum) << "," << q.e0() << "," << q.e1() << "," << q.e2() << "," << q.e3();
            };
            pose(rover.GetChassis());
            for (const auto& wheel : wheels)
                pose(wheel);
            for (auto id : {V_LF, V_RF, V_LB, V_RB}) {
                pose(rover.GetUpperArm(id));
                pose(rover.GetLowerArm(id));
                pose(rover.GetUpright(id));
            }
            for (int w = 0; w < 4; ++w) {
                const auto force = i ? fsi.GetFsiBodyForce(w) : ChVector3d(0, 0, 0);
                trace << "," << force.x() << "," << force.y() << "," << force.z();
            }
            trace << std::endl;
            // Compare an entire stationary material tile in the same window frame on both passes.
            if (sample_tile) {
                if (!left) {
                    reference.assign(points.begin() + offset, points.begin() + offset + count);
                } else if (reference.size() == count) {
                    double peak = 0, change = 0;
                    size_t different = 0;
                    for (size_t j = 0; j < count; ++j) {
                        const double err = (points.at(offset + j) - reference[j]).Length();
                        different += err != 0;
                        peak = std::max(peak, err);
                        double x = witness_x * pitch + (int(j % cells) + 0.5 - cells / 2) * spacing;
                        double y = witness_y * pitch + (int(j / cells % cells) + 0.5 - cells / 2) * spacing;
                        double z = terrain(x, y) - spacing * (0.5 + j / (cells * cells));
                        change = std::max(change, std::abs(reference[j].z() - z));
                    }
                    check << t << "," << witness_x << "," << witness_y << "," << strip_disk << "," << count << "," << different << "," << peak << "," << change << std::endl;
                    matched = 1;
                }
            }
            capture += elapsed() - now;
            if (i % 4000 == 0)
                std::cout << "frame," << t << "," << pos.x() << "," << pos.y() << "," << vel.x() << "," << distance << "," << a.disk_restores << "," << now << std::endl;
        }
        if (i == last_step)
            break;
        course.Drive(t, rover, *driver);
        fsi.DoStepDynamics(step);
        const auto delta = rover.GetChassisPos() - pos;
        distance += std::hypot(delta.x(), delta.y());
        if (!std::isfinite(distance) || delta.Length() > 10 * step || std::abs(pos.z() - terrain(pos.x(), pos.y()) - radius) > 0.36)
            throw std::runtime_error("Invalid chassis motion");
        for (int w = 0; w < 4; ++w)
            if (!std::isfinite(fsi.GetFsiBodyForce(w).Length2()) || !std::isfinite(fsi.GetFsiBodyTorque(w).Length2()))
                throw std::runtime_error("Invalid wheel load");
    }
    if (record)
        particles.close();
    auto a = window.GetStats();
    std::cout << "result," << distance << "," << elapsed() << "," << capture << "," << a.shifts << "," << a.disk_restores << "," << matched << std::endl;
}
}  // namespace

int main(int argc, char** argv) {
    try {
        const std::string_view option = argc > 3 ? argv[3] : "";
        const bool record = option == "--record";
        const bool smoke = option == "--smoke";
        int slope = -1;
        if (argc == 5 && option == "--slope") {
            slope = std::stoi(argv[4]);
            if (slope != 0 && slope != 5 && slope != 10)
                throw std::invalid_argument("Expected a slope of 0, 5 or 10 degrees.");
        } else if (argc != 3 && !(argc == 4 && (record || smoke))) {
            throw std::invalid_argument("Usage: demo_VIPER_Moon route.dem craters.txt [--smoke | --record | --slope degrees]");
        }
        Run(argv[1], argv[2], record, smoke, slope);
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }
}
