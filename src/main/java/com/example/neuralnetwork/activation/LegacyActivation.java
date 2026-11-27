package com.example.neuralnetwork.activation;

/**
 * ANCIENNE interface d'activation (API legacy), <b>incompatible</b> avec
 * {@link ActivationFunction}.
 *
 * <p>Differences volontaires :
 * <ul>
 *   <li>nom de methode {@code activate} (et non {@code apply}) ;</li>
 *   <li>types {@code float} (et non {@code double}) pour l'argument et le retour.</li>
 * </ul>
 *
 * <p>Un {@code LegacyActivation} <b>ne peut pas</b> etre passe directement la ou
 * un {@link ActivationFunction} est attendu. Utiliser
 * {@link LegacyActivationAdapter} pour l'adapter. <b>Ce code original n'est pas
 * modifie</b> (pattern Adapter : on adapte, on ne reecrit pas l'existant).
 */
public interface LegacyActivation {

    /**
     * @param input valeur d'entree (precision reduite {@code float})
     * @return sortie d'activation (precision reduite {@code float})
     */
    float activate(float input);
}
