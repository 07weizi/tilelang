/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */

#pragma once

#include "ascend/transform/auto_schedule/subcore.h"
#include "op/builtin.h"
#include "op/utils.h"

namespace tvm {
namespace tl {
namespace ascend {

class SubcoreProjector::ManualRewriter : public StmtExprMutator {
public:
  explicit ManualRewriter(SubcoreProjector *owner) : owner_(owner) {}

  Stmt Rewrite(const Stmt &body) { return ExpandVectorBody(body, false); }

private:
  Stmt CloneShards(const Stmt &body) {
    Array<Stmt> shards;
    for (int p = 0; p < 2; ++p)
      shards.push_back(Rewriter(owner_, p, false)(body));
    return SeqStmt::Flatten(shards);
  }

  bool NeedsShardClone(const Stmt &body) const {
    bool related = false;
    PostOrderVisit(body, [&](const ObjectRef &node) {
      if (const auto *var = node.as<VarNode>())
        related |= owner_->varying_.count(ffi::GetRef<Var>(var)) != 0;
      if (const auto *load = node.as<BufferLoadNode>())
        related |= owner_->Varies(load->buffer);
      if (const auto *store = node.as<BufferStoreNode>())
        related |= owner_->Varies(store->buffer);
      if (const auto *call = node.as<CallNode>()) {
        if (IsAscendCopyCall(call)) {
          AscendCopy copy(call->args, call->annotations);
          related |= owner_->Varies(copy->src) || owner_->Varies(copy->dst);
        }
      }
    });
    return related;
  }

  Array<Buffer> ProjectAllocBuffers(const Array<Buffer> &allocations) {
    Array<Buffer> result;
    for (const Buffer &buffer : allocations) {
      if (owner_->Varies(buffer)) {
        for (int p = 0; p < 2; ++p)
          result.push_back(owner_->BufferFor(buffer, p));
      } else {
        result.push_back(buffer);
      }
    }
    return result;
  }

  // The VF block supplies a register scope. Its statements use the same
  // shard decision as statements directly inside T.Vector().
  Stmt ExpandVectorBody(const Stmt &body, bool in_vector) {
    if (const auto *attr = body.as<AttrStmtNode>()) {
      if (owner_->Varies(attr->value))
        return CloneShards(body);
      AttrStmt result = ffi::GetRef<AttrStmt>(attr);
      result.CopyOnWrite()->body = ExpandVectorBody(attr->body, in_vector);
      return result;
    }
    if (const auto *realize = body.as<SBlockRealizeNode>()) {
      for (const PrimExpr &value : realize->iter_values)
        if (owner_->Varies(value))
          return CloneShards(body);
      SBlockRealize result = ffi::GetRef<SBlockRealize>(realize);
      result.CopyOnWrite()->block =
          Downcast<SBlock>(ExpandVectorBody(realize->block, in_vector));
      return result;
    }
    if (const auto *seq = body.as<SeqStmtNode>()) {
      Array<Stmt> result;
      for (const Stmt &stmt : seq->seq)
        result.push_back(ExpandVectorBody(stmt, in_vector));
      return SeqStmt::Flatten(result);
    }
    if (const auto *loop = body.as<ForNode>()) {
      if (owner_->Varies(loop->min) || owner_->Varies(loop->extent) ||
          (loop->step.has_value() && owner_->Varies(loop->step.value())))
        return CloneShards(body);
      Stmt expanded = ExpandVectorBody(loop->body, in_vector);
      if (expanded.same_as(loop->body))
        return body;
      For result = ffi::GetRef<For>(loop);
      result.CopyOnWrite()->body = expanded;
      return result;
    }
    if (const auto *branch = body.as<IfThenElseNode>()) {
      if (owner_->Varies(branch->condition))
        return CloneShards(body);
      Stmt then_body = ExpandVectorBody(branch->then_case, in_vector);
      Optional<Stmt> else_body = std::nullopt;
      if (branch->else_case.defined())
        else_body = ExpandVectorBody(branch->else_case.value(), in_vector);
      if (then_body.same_as(branch->then_case) &&
          ((!else_body.defined() && !branch->else_case.defined()) ||
           (else_body.defined() && branch->else_case.defined() &&
            else_body.value().same_as(branch->else_case.value()))))
        return body;
      return IfThenElse(branch->condition, then_body, else_body, branch->span);
    }
    if (const auto *block = body.as<SBlockNode>()) {
      const bool explicit_vector = block->name_hint == "VECTOR";
      const bool vf =
          block->name_hint == "SIMD_VF" || block->name_hint == "SIMT_VF";
      SBlock result = ffi::GetRef<SBlock>(block);
      result.CopyOnWrite()->body =
          ExpandVectorBody(block->body, in_vector || explicit_vector);
      if (explicit_vector || vf)
        result.CopyOnWrite()->alloc_buffers =
            ProjectAllocBuffers(block->alloc_buffers);
      if (explicit_vector)
        result.CopyOnWrite()->annotations.Set("vector_count", Integer(1));
      if (vf && !in_vector)
        return SBlock({}, {}, {}, "VECTOR", result, std::nullopt, {}, {},
                      {{"vector_count", Integer(1)}});
      return result;
    }
    if (const auto *eval = body.as<EvaluateNode>()) {
      if (HasCrossCoreSync(body) && !owner_->Varies(eval->value))
        return body;
    }
    return NeedsShardClone(body) ? CloneShards(body) : body;
  }

  SubcoreProjector *owner_;
};

// Manual projection only: no task scheduling or synchronization insertion.
inline SBlock SubcoreProjector::RewriteManual(const SBlock &root,
                                              const Var &sid, Target target) {
  SubcoreProjector projector(sid, 2, true);
  std::vector<ObjectRef> dependency_nodes;
  // Collect dependency producers once; preserve postorder for each propagation
  // round without revisiting unrelated TIR nodes.
  PostOrderVisit(root->body, [&](const ObjectRef &node) {
    if (node.as<BindNode>() || node.as<BufferStoreNode>() ||
        node.as<CallNode>())
      dependency_nodes.push_back(node);
  });
  // Analyze writes once across the entire body. A VF is a scope container,
  // not a separate dependency rule: each statement uses the same read/write
  // propagation as a statement outside the VF.
  auto written_ub = [&](const PrimExpr &arg) -> ffi::Optional<Var> {
    const auto *pointer = arg.as<CallNode>();
    if (!pointer)
      return std::nullopt;
    if (pointer->op.same_as(tl::access_ptr())) {
      ICHECK_EQ(pointer->args.size(), 3);
      const auto *base = pointer->args[0].as<BufferLoadNode>();
      const auto *mask = pointer->args[2].as<IntImmNode>();
      ICHECK(base && mask)
          << "Invalid tl.access_ptr in manual dual_copy projection";
      if ((mask->value & kAccessWrite) && IsSharedBuffer(base->buffer))
        return base->buffer->data;
    } else if (pointer->op.same_as(tl::region())) {
      AccessRegion access = NormalizeToAccessRegion(ffi::GetRef<Call>(pointer));
      if ((access.access_mask & kAccessWrite) &&
          IsSharedBuffer(access.region->buffer))
        return access.region->buffer->data;
    }
    return std::nullopt;
  };
  bool changed = true;
  while (changed) {
    changed = false;
    for (const ObjectRef &node : dependency_nodes) {
      if (const auto *bind = node.as<BindNode>())
        if (projector.Varies(bind->value))
          changed |= projector.varying_.insert(bind->var).second;
      if (const auto *store = node.as<BufferStoreNode>()) {
        if (IsSharedBuffer(store->buffer) && projector.Varies(store->value)) {
          bool indexed_by_sid = false;
          for (const PrimExpr &index : store->indices)
            indexed_by_sid |= projector.Varies(index);
          if (!indexed_by_sid)
            changed |= projector.varying_.insert(store->buffer->data).second;
        }
      }
      const auto *call = node.as<CallNode>();
      if (!call)
        continue;
      Array<Var> destinations;
      bool dependent = false;
      for (const PrimExpr &arg : call->args) {
        if (auto destination = written_ub(arg)) {
          if (!projector.Varies(arg))
            destinations.push_back(destination.value());
        } else {
          dependent |= projector.Varies(arg);
        }
      }
      if (dependent)
        for (const Var &destination : destinations)
          changed |= projector.varying_.insert(destination).second;
    }
  }
  Stmt body = ManualRewriter(&projector).Rewrite(root->body);
  return Finish(root, std::move(body), projector, target, false);
}

} // namespace ascend
} // namespace tl
} // namespace tvm
