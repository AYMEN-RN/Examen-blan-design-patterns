package com.example.neuralnetwork.activation;

/**
 * Activation identite : {@code f(x) = x}. Sortie = somme ponderee + biais.
 *
 * <p>Defaut minimal pour la Phase 1 afin de rendre la propagation avant
 * testable. La famille Strategy complete arrive en Phase 2.
 */
public final class IdentityActivation implements ActivationFunction {

    @Override
    public double apply(double weightedSum) {
        return weightedSum;
    }
}
