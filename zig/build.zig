const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{ .preferred_optimize_mode = .ReleaseFast });

    // Binario nativo principal (Entropy ML v7 modular — Zig 0.17.1)
    const exe_mod = b.createModule(.{
        .root_source_file = b.path("main.zig"),
        .target = target,
        .optimize = optimize,
    });
    const exe = b.addExecutable(.{
        .name = "entropy_ml_v7",
        .root_module = exe_mod,
    });
    b.installArtifact(exe);

    const run_cmd = b.addRunArtifact(exe);
    run_cmd.step.dependOn(b.getInstallStep());
    if (b.args) |args| run_cmd.addArgs(args);
    const run_step = b.step("bench", "Run native ReleaseFast benchmark suite");
    run_step.dependOn(&run_cmd.step);

    // Tests unitarios automaticos y rapidos (v7 modular)
    const test_mod = b.createModule(.{
        .root_source_file = b.path("main.zig"),
        .target = target,
        .optimize = .ReleaseSafe,
    });
    const tests_v7 = b.addTest(.{
        .root_module = test_mod,
    });
    const run_tests_v7 = b.addRunArtifact(tests_v7);
    const test_step = b.step("test", "Run automated Zig unit tests for v7");
    test_step.dependOn(&run_tests_v7.step);

    // Build WebAssembly freestanding (zero-GC, modo punteros)
    const wasm_target = b.resolveTargetQuery(.{
        .cpu_arch = .wasm32,
        .os_tag = .freestanding,
    });
    const wasm_mod = b.createModule(.{
        .root_source_file = b.path("wasm_entry.zig"),
        .target = wasm_target,
        .optimize = .ReleaseFast,
    });
    const wasm = b.addExecutable(.{
        .name = "entropy_ml",
        .root_module = wasm_mod,
    });
    wasm.entry = .disabled;
    wasm.rdynamic = true;
    wasm.stack_size = 2 * 1024 * 1024;
    const install_wasm = b.addInstallFile(wasm.getEmittedBin(), "../public/entropy_ml.wasm");
    const wasm_step = b.step("wasm", "Compile Zig v7 engine to public/entropy_ml.wasm");
    wasm_step.dependOn(&install_wasm.step);
}
