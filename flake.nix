{
  description = "python dev shell for uv";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs =
    { nixpkgs, ... }:
    let
      systems = [
        "x86_64-linux"
        "aarch64-linux"
        "x86_64-darwin"
        "aarch64-darwin"
      ];
      forAllSystems = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});
    in
    {
      devShells = forAllSystems (pkgs: {
        default = pkgs.mkShell {
          packages = [
            pkgs.uv
            pkgs.python311
            pkgs.rsync
            pkgs.basedpyright
          ]
          # torch.compile on XPU: Triton builds its launcher with g++ against ze_api.h / -lze_loader
          ++ pkgs.lib.optionals pkgs.stdenv.hostPlatform.isLinux [ pkgs.level-zero ];
          # use Nix's interpreter instead of uv-downloaded builds
          env = {
            UV_PYTHON_DOWNLOADS = "never";
            UV_PYTHON = "${pkgs.python311}/bin/python3.11";
          };
          # PyPI wheels (torch+xpu) need libstdc++ etc. from nix-ld, the Level Zero
          # loader (not bundled in the wheel), and the host's Intel compute runtime
          # (intel-compute-runtime, exposed by NixOS under /run/opengl-driver).
          # oneDNN also JIT-builds some GPU kernels through OpenCL; the wheel's ICD
          # loader only searches /etc/OpenCL/vendors, which NixOS doesn't populate.
          shellHook = pkgs.lib.optionalString pkgs.stdenv.hostPlatform.isLinux ''
            export LD_LIBRARY_PATH=${pkgs.level-zero}/lib''${NIX_LD_LIBRARY_PATH:+:$NIX_LD_LIBRARY_PATH}:/run/opengl-driver/lib''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
            export OCL_ICD_VENDORS=/run/opengl-driver/etc/OpenCL/vendors
          '';
        };
      });
    };
}
