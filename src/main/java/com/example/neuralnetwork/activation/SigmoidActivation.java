package com.example.neuralnetwork.activation;

/**
 * Activation sigmoide : {@code f(x) = 1 / (1 + e^-x)}.
 *
 * <p>Sortie strictement comprise dans ]0, 1[ pour une entree finie ; tend vers
 * 0 pour {@code x -> -inf} et vers 1 pour {@code x -> +inf} ; {@code f(0)=0.5}.
 *
 * <p>Implementation <b>numeriquement stable</b> : on choisit la branche qui
 * evite l'overflow de {@code Math.exp} pour de tres grands arguments
 * ({@code |x|} eleve ne produit jamais de {@code NaN} ni d'infini indesirable).
 */
public final class SigmoidActivation implements ActivationFunction {

    @Override
    public double apply(double x) {
        if (x >= 0.0) {
            double e = Math.exp(-x);
            return 1.0 / (1.0 + e);
        } else {
            double e = Math.exp(x);
            return e / (1.0 + e);
        }
    }
}
