"""Stdlib-only, diagnostic-only adaptation of the immutable v6 update."""
import ast
import hashlib


def adapted_update(source):
    replacements = {
        'head_param=next(runtime.model.action_model.parameters())':
        'head_param=next(p for p in runtime.model.action_model.parameters() if p.requires_grad)',
        'align_grad=torch.autograd.grad(weight*alignment,features[8],retain_graph=True)[0]':
        'align_grad=torch.autograd.grad(weight*alignment,features[runtime.teacher_alignment_layer],retain_graph=True)[0]',
    }
    result = source
    for old, new in replacements.items():
        assert result.count(old) == 1, old
        result = result.replace(old, new)
    assert result.count("checks['weighted_alignment_gradient_H8_norm']") == 2
    result = result.replace("checks['weighted_alignment_gradient_H8_norm']",
                            "checks['weighted_alignment_gradient_selected_norm']")

    class WithoutDiagnostics(ast.NodeTransformer):
        def visit_If(self, node):
            if isinstance(node.test, ast.Name) and node.test.id == 'diagnostic':
                return None
            return self.generic_visit(node)

    def arithmetic(text):
        return ast.dump(WithoutDiagnostics().visit(ast.parse(text)), include_attributes=False)

    assert arithmetic(source) == arithmetic(result), 'Changed optimization arithmetic'
    return result, dict(
        non_diagnostic_AST_exact=True,
        original_update_sha256=hashlib.sha256(source.encode()).hexdigest(),
        adapted_update_sha256=hashlib.sha256(result.encode()).hexdigest(),
        changes=['select trainable action parameter for diagnostic',
                 'measure alignment gradient at actual selected teacher layer',
                 'rename selected-layer diagnostic field'])
