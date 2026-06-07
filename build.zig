const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    // Where llama.cpp was built (see README: cmake build under vendor/llama.cpp/build).
    const llama_include = b.path("vendor/llama.cpp/include");
    const ggml_include = b.path("vendor/llama.cpp/ggml/include");
    const llama_libdir = b.path("vendor/llama.cpp/build/bin");

    // C interop the 0.16 way: translate llama.h in the build system into an
    // importable Zig module (`@import("llama")`). No @cImport in source.
    const llama_c = b.addTranslateC(.{
        .root_source_file = b.path("src/zllama_c.h"),
        .target = target,
        .optimize = optimize,
    });
    llama_c.addIncludePath(llama_include);
    llama_c.addIncludePath(ggml_include);
    const llama_mod = llama_c.createModule();

    const exe = b.addExecutable(.{
        .name = "zllama",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "llama", .module = llama_mod },
            },
        }),
    });

    exe.root_module.link_libc = true;
    exe.root_module.link_libcpp = true;

    // Link libllama + the ggml backend libs (built as dylibs).
    exe.root_module.addLibraryPath(llama_libdir);
    for ([_][]const u8{ "llama", "ggml", "ggml-base", "ggml-cpu", "ggml-metal", "ggml-blas", "ggml-rpc" }) |lib| {
        exe.root_module.linkSystemLibrary(lib, .{});
    }

    // Apple frameworks the Metal/BLAS backends need at link time.
    if (target.result.os.tag == .macos) {
        for ([_][]const u8{ "Metal", "MetalKit", "Foundation", "Accelerate" }) |fw| {
            exe.root_module.linkFramework(fw, .{});
        }
    }

    // So the dylibs resolve at runtime without DYLD_LIBRARY_PATH.
    exe.root_module.addRPath(llama_libdir);

    b.installArtifact(exe);

    const run_cmd = b.addRunArtifact(exe);
    run_cmd.step.dependOn(b.getInstallStep());
    if (b.args) |args| run_cmd.addArgs(args);
    const run_step = b.step("run", "Run zllama");
    run_step.dependOn(&run_cmd.step);
}
