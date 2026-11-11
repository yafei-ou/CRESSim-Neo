#include "engine/runtime.h"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace cressim::neo;

namespace
{
void check(bool value, const char *message)
{
    if (!value) throw std::runtime_error(message);
}
}

// Switch between prescribed boundaries and a dynamic rigid body in one world.
// Static bounds changed during the fast path must be rebuilt for the fallback.
int main(int argc,char **argv)
{
    try
    {
        engine::RuntimeConfig config;
        config.physicsDesc.experimentalCudaBackend = !(argc>1 && std::string(argv[1])=="--native");
        config.physicsDesc.substeps = 2;
        config.physicsDesc.defaultIterations = 12;
        config.physicsDesc.enableBlockingReadback = true;
        engine::Runtime runtime;
        check(runtime.initialize(config), "Runtime initialization failed");
        auto &world = runtime.getWorld();
        const auto floor = world.createEntity(), ball = world.createEntity();
        engine::TransformComponent floorPose, ballPose;
        floorPose.worldTransform.position = {0, -.1f, 0};
        ballPose.worldTransform.position = {0, .17f, 0};
        world.setTransform(floor, floorPose);
        world.setTransform(ball, ballPose);
        engine::RigidBodyComponent floorBody, ballBody;
        floorBody.bodyType = physics::RigidBodyType::Static;
        floorBody.inverseMass = 0;
        ballBody.bodyType = physics::RigidBodyType::Kinematic;
        ballBody.inverseMass = 0;
        world.setRigidBody(floor, floorBody);
        world.setRigidBody(ball, ballBody);
        engine::ColliderComponent box, sphere;
        box.shapeType = physics::ColliderShapeType::Box;
        box.shapeParams = {2, .1f, 2, 0};
        sphere.shapeType = physics::ColliderShapeType::Sphere;
        sphere.shapeParams = {.15f, 0, 0, 0};
        world.addCollider(floor, box);
        world.addCollider(ball, sphere);
        common::FrameContext frame;
        frame.deltaSeconds = 1.f / 60;
        auto advance = [&](unsigned steps)
        {
            for (unsigned i = 0; i < steps; ++i)
            {
                runtime.prepare();
                check(runtime.uploadWorld() && runtime.stepPhysics(frame), "Physics step failed");
                runtime.endFrame(frame);
                ++frame.frameIndex;
                frame.timeSeconds += frame.deltaSeconds;
            }
        };
        for (float floorTop : {0.f, -.3f})
        {
            ballBody.bodyType = physics::RigidBodyType::Kinematic;
            ballBody.inverseMass = 0;
            world.setRigidBody(ball, ballBody);
            ballPose.worldTransform.position = {0, .17f, 0};
            world.setTransform(ball, ballPose);
            floorPose.worldTransform.position.y = floorTop - .1f;
            world.setTransform(floor, floorPose);
            advance(3);
            ballBody.bodyType = physics::RigidBodyType::Dynamic;
            ballBody.inverseMass = 1;
            ballBody.inverseInertiaLocal = {111.111f, 111.111f, 111.111f};
            world.setRigidBody(ball, ballBody);
            advance(100);
            const auto *state = world.physicsWorld().tryGetRigidBody(ball);
            check(state && std::isfinite(state->position.y), "Invalid fallback position");
            check(std::abs(state->position.y - (floorTop + .15f)) < .015f,
                  "Dynamic body did not rest on the current static floor after fallback");
        }
        std::cout << "Kinematic boundary fallback and static-bound rebuild passed\n";
        return 0;
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
