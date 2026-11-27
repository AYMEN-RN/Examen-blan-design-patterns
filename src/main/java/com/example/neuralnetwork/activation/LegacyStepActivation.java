package com.example.neuralnetwork.activation;

/**
 * Ancienne implementation concrete (legacy), <b>non modifiee</b>.
 *
 * <p>Fonction a seuil (Heaviside) en {@code float} :
 * {@code activate(x) = 1.0f si x >= 0, sinon 0.0f}.
 *
 * <p>Implemente {@link LegacyActivation} (et NON {@link ActivationFunction}) ;
 * utiliser {@link LegacyActivationAdapter} pour l'integrer au systeme actuel.
 */
public final class LegacyStepActivation implements LegacyActivation {

    @Override
    public float activate(float input) {
        return input >= 0.0f ? 1.0f : 0.0f;
    }
}
