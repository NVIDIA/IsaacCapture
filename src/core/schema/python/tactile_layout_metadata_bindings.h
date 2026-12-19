// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "schema_array_views.h"
#include "schema_serialized.h"

#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <schema/tactile_layout_metadata_generated.h>
#include <schema/tactile_layout_metadata_validation.hpp>

#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace core
{

inline std::shared_ptr<Sha256Digest> tactile_digest(const py::bytes& value, const char* field_name)
{
    const auto bytes = static_cast<std::string>(value);
    if (bytes.size() != 32)
    {
        throw py::value_error(std::string(field_name) + ": expected 32 raw SHA-256 bytes");
    }
    return std::make_shared<Sha256Digest>(
        flatbuffers::span<const uint8_t, 32>(reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size()));
}

inline py::bytes tactile_digest_bytes(const Sha256Digest& digest)
{
    return py::bytes(reinterpret_cast<const char*>(digest.bytes()->data()), digest.bytes()->size());
}

template <typename T, typename Address>
py::array_t<T> mesh_taxel_field(py::object owner, py::ssize_t width, Address address)
{
    const auto* taxels = owner.cast<const Serialized<MeshBarycentric>&>()->taxels();
    if (taxels->size() == 0)
    {
        if (width == 0)
            return py::array_t<T>(0);
        return py::array_t<T>(std::vector<py::ssize_t>{ 0, width });
    }
    auto view = strided_field_view<T>(owner, address(*taxels->Get(0)), sizeof(MeshTaxelBinding), taxels->size(), width);
    view.attr("setflags")(false);
    return view;
}

inline void validate_tactile_layout_metadata_for_python(const TactileLayoutMetadata& metadata)
{
    try
    {
        verify_tactile_layout_metadata(metadata);
    }
    catch (const std::runtime_error& error)
    {
        throw py::value_error(error.what());
    }
}

inline void bind_tactile_layout_metadata(py::module& m)
{
    using FloatRows = py::array_t<float, py::array::c_style | py::array::forcecast>;

    serialized_class<MeshAssetRef>(m, "MeshAssetRef", "Manifest identity and ordered mesh topology.")
        .def(py::init(
                 [](const py::bytes& manifest, const py::bytes& topology, const std::optional<std::string>& uri)
                 {
                     if (uri && uri->empty())
                         throw py::value_error("model_manifest_uri: expected a nonempty URI when present");
                     MeshAssetRefT native;
                     native.model_manifest_sha256 = tactile_digest(manifest, "model_manifest_sha256");
                     native.topology_sha256 = tactile_digest(topology, "topology_sha256");
                     native.model_manifest_uri = uri.value_or("");
                     return pack<MeshAssetRef>(native);
                 }),
             py::arg("model_manifest_sha256"), py::arg("topology_sha256"), py::arg("model_manifest_uri") = py::none())
        .def_property_readonly("model_manifest_sha256", [](const Serialized<MeshAssetRef>& self)
                               { return tactile_digest_bytes(*self->model_manifest_sha256()); })
        .def_property_readonly("topology_sha256", [](const Serialized<MeshAssetRef>& self)
                               { return tactile_digest_bytes(*self->topology_sha256()); })
        .def_property_readonly("model_manifest_uri",
                               [](const Serialized<MeshAssetRef>& self) -> std::optional<std::string>
                               {
                                   const auto* uri = self->model_manifest_uri();
                                   return uri == nullptr ? std::nullopt : std::optional(uri->str());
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

    const auto triangle_index_offset = FBS_FIELD_OFFSET(MeshTaxelBinding, triangle_index);
    serialized_class<MeshBarycentric>(m, "MeshBarycentric", "Ordered mesh anchors, tangents and footprints.")
        .def(
            py::init(
                [](const py::array& triangle_indices, const FloatRows& barycentric_uv,
                   const FloatRows& tangent_coefficients, const std::vector<Serialized<RectangleFootprint>>& footprints)
                {
                    const auto kind = triangle_indices.dtype().kind();
                    if (triangle_indices.ndim() != 1 || (kind != 'i' && kind != 'u'))
                        throw py::value_error("triangle_indices: expected a one-dimensional integer array");
                    const auto indices =
                        py::array_t<int64_t, py::array::c_style | py::array::forcecast>(triangle_indices);
                    const auto count = indices.shape(0);
                    if (barycentric_uv.ndim() != 2 || barycentric_uv.shape(0) != count || barycentric_uv.shape(1) != 2)
                        throw py::value_error("barycentric_uv: expected an (N, 2) array matching triangle_indices");
                    if (tangent_coefficients.ndim() != 2 || tangent_coefficients.shape(0) != count ||
                        tangent_coefficients.shape(1) != 2)
                        throw py::value_error("tangent_coefficients: expected an (N, 2) array matching triangle_indices");

                    MeshBarycentricT native;
                    native.taxels.reserve(count);
                    for (py::ssize_t i = 0; i < count; ++i)
                    {
                        const auto index = *indices.data(i);
                        if (index < 0 || index > std::numeric_limits<uint32_t>::max())
                            throw py::value_error("triangle_indices: expected values in the uint32 range");
                        native.taxels.emplace_back(static_cast<uint32_t>(index),
                                                   flatbuffers::span<const float, 2>(barycentric_uv.data(i, 0), 2),
                                                   flatbuffers::span<const float, 2>(tangent_coefficients.data(i, 0), 2));
                    }
                    for (const auto& rectangle : footprints)
                    {
                        RectangleFootprintT shape;
                        rectangle->UnPackTo(&shape);
                        auto footprint = std::make_shared<TaxelFootprintT>();
                        footprint->shape.Set(std::move(shape));
                        native.footprints.push_back(std::move(footprint));
                    }
                    return pack<MeshBarycentric>(native);
                }),
            py::arg("triangle_indices"), py::arg("barycentric_uv"), py::arg("tangent_coefficients"),
            py::arg("footprints"))
        .def_property_readonly("triangle_indices",
                               [triangle_index_offset](py::object self)
                               {
                                   return mesh_taxel_field<uint32_t>(
                                       self, 0,
                                       [&](const MeshTaxelBinding& taxel)
                                       { return fbs_field_address<uint32_t>(taxel, triangle_index_offset); });
                               })
        .def_property_readonly("barycentric_uv",
                               [](py::object self)
                               {
                                   return mesh_taxel_field<float>(self, 2,
                                                                  [](const MeshTaxelBinding& taxel)
                                                                  { return taxel.barycentric_uv()->data(); });
                               })
        .def_property_readonly("tangent_coefficients",
                               [](py::object self)
                               {
                                   return mesh_taxel_field<float>(self, 2,
                                                                  [](const MeshTaxelBinding& taxel)
                                                                  { return taxel.tangent_coefficients()->data(); });
                               })
        .def_property_readonly("footprints",
                               [](const Serialized<MeshBarycentric>& self)
                               {
                                   std::vector<Serialized<RectangleFootprint>> footprints;
                                   footprints.reserve(self->footprints()->size());
                                   for (const auto* footprint : *self->footprints())
                                   {
                                       const auto* rectangle = footprint->shape_as_RectangleFootprint();
                                       if (rectangle == nullptr)
                                           throw py::value_error("unsupported tactile footprint shape");
                                       footprints.push_back(self.narrow(rectangle));
                                   }
                                   return footprints;
                               });

    serialized_class<MeshTactileLayout>(m, "MeshTactileLayout", "A mesh asset and its ordered tactile binding.")
        .def(py::init(
                 [](const Serialized<MeshAssetRef>& asset, const Serialized<MeshBarycentric>& binding)
                 {
                     MeshTactileLayoutT native;
                     native.asset = std::make_shared<MeshAssetRefT>();
                     native.binding = std::make_shared<MeshBarycentricT>();
                     asset->UnPackTo(native.asset.get());
                     binding->UnPackTo(native.binding.get());
                     return pack<MeshTactileLayout>(native);
                 }),
             py::arg("asset"), py::arg("binding"))
        .def_property_readonly(
            "asset", [](const Serialized<MeshTactileLayout>& self) { return self.narrow(self->asset()); })
        .def_property_readonly(
            "binding", [](const Serialized<MeshTactileLayout>& self) { return self.narrow(self->binding()); });

    serialized_class<TactileLayoutEntry>(m, "TactileLayoutEntry", "An alternative layout identified within one stream.")
        .def(py::init(
                 [](const std::string& layout_id, const Serialized<MeshTactileLayout>& layout)
                 {
                     if (layout_id.empty())
                         throw py::value_error("TactileLayoutMetadata.layout_id: expected a nonempty layout ID");
                     TactileLayoutEntryT native;
                     native.layout_id = layout_id;
                     MeshTactileLayoutT mesh;
                     layout->UnPackTo(&mesh);
                     native.layout.Set(std::move(mesh));
                     return pack<TactileLayoutEntry>(native);
                 }),
             py::arg("layout_id"), py::arg("layout"))
        .def_property_readonly("layout_id", string_field(&TactileLayoutEntry::layout_id))
        .def_property_readonly("layout", [](const Serialized<TactileLayoutEntry>& self)
                               { return self.narrow(self->layout_as_MeshTactileLayout()); });

    serialized_class<TactileLayoutMetadata>(m, "TactileLayoutMetadata", "Static layout alternatives for one force stream.")
        .def(py::init(
                 [](const std::vector<Serialized<TactileLayoutEntry>>& layouts)
                 {
                     if (layouts.empty())
                         throw py::value_error("TactileLayoutMetadata.layouts: expected at least one layout");
                     TactileLayoutMetadataT native;
                     native.layouts = to_native_vector(layouts, "layouts");
                     flatbuffers::FlatBufferBuilder builder;
                     FinishTactileLayoutMetadataBuffer(builder, TactileLayoutMetadata::Pack(builder, &native));
                     auto metadata = Serialized<TactileLayoutMetadata>::adopt(builder);
                     validate_tactile_layout_metadata_for_python(*metadata);
                     return metadata;
                 }),
             py::arg("layouts"))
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
                validate_tactile_layout_metadata_for_python(*GetTactileLayoutMetadata(data));
                return Serialized<TactileLayoutMetadata>::adopt(std::vector<uint8_t>(data, data + bytes.size()));
            },
            py::arg("encoded"))
        .def_property_readonly("layouts", [](const Serialized<TactileLayoutMetadata>& self)
                               { return narrow_vector(self, self->layouts()); })
        .def_property_readonly(
            "taxel_count", [](const Serialized<TactileLayoutMetadata>& self) { return tactile_taxel_count(*self); })
        .def(
            "get_layout",
            [](const Serialized<TactileLayoutMetadata>& self, const std::string& layout_id)
            {
                for (const auto* entry : *self->layouts())
                {
                    if (entry->layout_id()->string_view() == layout_id)
                        return self.narrow(entry);
                }
                throw py::key_error(layout_id);
            },
            py::arg("layout_id"), "Read the layout entry for this ID, or raise KeyError.");
}

} // namespace core
