// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "schema_serialized.h"

#include <pybind11/stl.h>
#include <schema/tactile_layout_metadata_generated.h>
#include <schema/tactile_layout_metadata_validation.hpp>

#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace core
{

template <typename T>
void validate_for_python(const T& value, void (*verify)(const T&))
{
    try
    {
        verify(value);
    }
    catch (const std::runtime_error& error)
    {
        throw py::value_error(error.what());
    }
}

inline void bind_tactile_layout_metadata(py::module& m)
{
    py::enum_<SomaLod>(m, "SomaLod")
        .value("UNSPECIFIED", SomaLod_UNSPECIFIED)
        .value("MID", SomaLod_MID)
        .value("LOW", SomaLod_LOW)
        .value("XLO", SomaLod_XLO);
    py::enum_<MeshRef>(m, "MeshRef").value("NONE", MeshRef_NONE).value("SomaMesh", MeshRef_SomaMesh);

    py::enum_<TaxelFootprint>(m, "TaxelFootprint")
        .value("NONE", TaxelFootprint_NONE)
        .value("RectangleFootprint", TaxelFootprint_RectangleFootprint);

    serialized_class<SomaMesh>(m, "SomaMesh", "SOMA-X hand mesh and SHA-256 of SOMAHand.npz.")
        .def(py::init(
                 [](const std::string& version, SomaLod lod, SomaHandSide hand_side, const py::bytes& geometry_sha256)
                 {
                     const auto bytes = static_cast<std::string>(geometry_sha256);
                     if (bytes.size() != 32)
                         throw py::value_error("geometry_sha256: expected 32 raw SHA-256 bytes");
                     SomaMeshT native;
                     native.version = version;
                     native.lod = lod;
                     native.hand_side = hand_side;
                     native.geometry_sha256 = std::make_shared<Sha256Digest>(flatbuffers::span<const uint8_t, 32>(
                         reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size()));
                     auto asset = pack<SomaMesh>(native);
                     validate_for_python(*asset, verify_soma_mesh);
                     return asset;
                 }),
             py::arg("version"), py::arg("lod"), py::arg("hand_side"), py::arg("geometry_sha256"))
        .def_property_readonly("version", string_field(&SomaMesh::version))
        .def_property_readonly("lod", field(&SomaMesh::lod))
        .def_property_readonly("hand_side", field(&SomaMesh::hand_side))
        .def_property_readonly("geometry_sha256",
                               [](const Serialized<SomaMesh>& self)
                               {
                                   const auto* bytes = self->geometry_sha256()->bytes();
                                   return py::bytes(reinterpret_cast<const char*>(bytes->data()), bytes->size());
                               });

    serialized_class<RectangleFootprint>(m, "RectangleFootprint", "A taxel-aligned rectangle in meters.")
        .def(py::init(
                 [](float width_m, float height_m)
                 {
                     RectangleFootprintT native;
                     native.width_m = width_m;
                     native.height_m = height_m;
                     return pack<RectangleFootprint>(native);
                 }),
             py::arg("width_m"), py::arg("height_m"))
        .def_property_readonly("width_m", field(&RectangleFootprint::width_m))
        .def_property_readonly("height_m", field(&RectangleFootprint::height_m));

    py::class_<BarycentricBinding>(m, "BarycentricBinding", "Surface anchor and tangent on an ordered triangle.")
        .def(py::init(
                 [](int64_t triangle_index, const std::array<float, 2>& barycentric_uv,
                    const std::array<float, 2>& tangent_coefficients)
                 {
                     if (triangle_index < 0 || triangle_index > std::numeric_limits<uint32_t>::max())
                         throw py::value_error("triangle_index: expected a value in the uint32 range");
                     return BarycentricBinding(static_cast<uint32_t>(triangle_index),
                                               flatbuffers::span<const float, 2>(barycentric_uv),
                                               flatbuffers::span<const float, 2>(tangent_coefficients));
                 }),
             // Implicit integer conversion can silently truncate NumPy floating-point scalars.
             py::arg("triangle_index").noconvert(), py::arg("barycentric_uv"), py::arg("tangent_coefficients"))
        .def_property_readonly("triangle_index", &BarycentricBinding::triangle_index)
        .def_property_readonly("barycentric_uv",
                               [](const BarycentricBinding& self)
                               {
                                   const auto* uv = self.barycentric_uv();
                                   return py::make_tuple(uv->Get(0), uv->Get(1));
                               })
        .def_property_readonly("tangent_coefficients",
                               [](const BarycentricBinding& self)
                               {
                                   const auto* tangent = self.tangent_coefficients();
                                   return py::make_tuple(tangent->Get(0), tangent->Get(1));
                               });

    serialized_class<MeshTaxel>(m, "MeshTaxel", "A surface binding and its taxel-aligned footprint.")
        .def(py::init(
                 [](const BarycentricBinding& binding, const Serialized<RectangleFootprint>& footprint)
                 {
                     MeshTaxelT native;
                     native.binding = std::make_shared<BarycentricBinding>(binding);
                     RectangleFootprintT rectangle;
                     footprint->UnPackTo(&rectangle);
                     native.footprint.Set(std::move(rectangle));
                     return pack<MeshTaxel>(native);
                 }),
             py::arg("binding"), py::arg("footprint"))
        .def_property_readonly("binding", field(&MeshTaxel::binding), py::return_value_policy::reference_internal)
        .def_property_readonly("footprint_type", field(&MeshTaxel::footprint_type))
        .def_property_readonly("footprint", [](const Serialized<MeshTaxel>& self)
                               { return self.narrow(self->footprint_as_RectangleFootprint()); });

    serialized_class<MeshTactileLayout>(m, "MeshTactileLayout", "A mesh asset and its taxels in force-stream order.")
        .def(py::init(
                 [](const Serialized<SomaMesh>& asset, const std::vector<Serialized<MeshTaxel>>& taxels)
                 {
                     MeshTactileLayoutT native;
                     SomaMeshT soma;
                     asset->UnPackTo(&soma);
                     native.asset.Set(std::move(soma));
                     native.taxels = to_native_vector(taxels, "taxels");
                     auto layout = pack<MeshTactileLayout>(native);
                     validate_for_python(*layout, verify_tactile_mesh_layout);
                     return layout;
                 }),
             py::arg("asset"), py::arg("taxels"))
        .def_property_readonly("asset_type", field(&MeshTactileLayout::asset_type))
        .def_property_readonly(
            "asset", [](const Serialized<MeshTactileLayout>& self) { return self.narrow(self->asset_as_SomaMesh()); })
        .def_property_readonly(
            "taxels", [](const Serialized<MeshTactileLayout>& self) { return narrow_vector(self, self->taxels()); });

    serialized_class<TactileLayoutMetadata>(m, "TactileLayoutMetadata", "Static taxels for one force stream.")
        .def(py::init(
                 [](const Serialized<MeshTactileLayout>& mesh)
                 {
                     TactileLayoutMetadataT native;
                     native.mesh = std::make_shared<MeshTactileLayoutT>();
                     mesh->UnPackTo(native.mesh.get());
                     flatbuffers::FlatBufferBuilder builder;
                     FinishTactileLayoutMetadataBuffer(builder, TactileLayoutMetadata::Pack(builder, &native));
                     auto metadata = Serialized<TactileLayoutMetadata>::adopt(builder);
                     validate_for_python(*metadata, verify_tactile_layout_metadata);
                     return metadata;
                 }),
             py::arg("mesh"))
        .def_static(
            "from_bytes",
            [](const py::bytes& encoded)
            {
                const auto bytes = static_cast<std::string>(encoded);
                if (bytes.size() >= FLATBUFFERS_MAX_BUFFER_SIZE)
                    throw py::value_error("tactile layout metadata buffer exceeds the FlatBuffers size limit");
                const auto* data = reinterpret_cast<const uint8_t*>(bytes.data());
                flatbuffers::Verifier verifier(data, bytes.size());
                if (!VerifyTactileLayoutMetadataBuffer(verifier))
                    throw py::value_error("invalid TactileLayoutMetadata FlatBuffer");
                validate_for_python(*GetTactileLayoutMetadata(data), verify_tactile_layout_metadata);
                return Serialized<TactileLayoutMetadata>::adopt(std::vector<uint8_t>(data, data + bytes.size()));
            },
            py::arg("encoded"))
        .def_property_readonly(
            "mesh", [](const Serialized<TactileLayoutMetadata>& self) { return self.narrow(self->mesh()); })
        .def_property_readonly(
            "taxel_count", [](const Serialized<TactileLayoutMetadata>& self) { return tactile_taxel_count(*self); });
}

} // namespace core
